#!/usr/bin/env python3
"""
Balanced scenario test + end-to-end check (Ollama, standard library only).

  python3 scripts/eval_scenarios.py --name qwen3-4b-fitkoc --model hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M
  python3 scripts/eval_scenarios.py --name qwen3-4b-base   --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M

1. Scenario test: the last turn of every scenario in data/eval_senaryolar.jsonl
   (AI-written, evaluation only, see scripts/make_eval_scenarios.py), scored with
   eval_toolcall.py (scorer v2) and broken down by tool and by scenario type.
2. End-to-end check: for every "tam"/"opsiyon" scenario the model's OWN tool call is
   executed with scripts/fitkoc_tools.py (the same code as the app), the result is fed
   back, and the model writes the final answer. Two results (see e2e_metrics):
   "ran and wrote text" and "the user's request was met" (right tool, the user's own
   arguments, nothing invented, a >10 % calorie gap in the nutrition plan is mentioned).

  python3 scripts/eval_scenarios.py --rescore   # score the saved runs again, no model needed

The scenarios are not secret, so all outputs are written to results/scenarios/<name>.json.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_ollama as O  # noqa: E402
import eval_toolcall as E  # noqa: E402
from fitkoc_tools import calistir  # noqa: E402
from run_meta import eval_meta  # noqa: E402

TOOLS = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
TI = {t["function"]["name"]: t["function"] for t in TOOLS}
OUT = ROOT / "results" / "scenarios"


def generate(model, ctx, mode, template, max_tokens=300):
    if mode == "hf":
        return O.gen_hf(model, O.render_hf(ctx, TOOLS, template), max_tokens)
    return O.gen_raw(model, O.render_qwen(ctx, TOOLS), max_tokens)


def kcal_gap_mentioned(answer, result):
    """True/False when the plan's approximate calories are >10 % off the target, else None.
    True needs the plan's calories (as calories) in a sentence without a negation, and the target or the
    difference somewhere in the answer: "Bu plan 2450 kalori değildir" does not tell the user anything."""
    if not isinstance(result, dict) or "hedef_kalori" not in result or "yaklasik_kalori" not in result:
        return None
    t, y = result["hedef_kalori"], result["yaklasik_kalori"]
    if abs(y - t) <= 0.10 * t:
        return None
    answer = answer or ""
    if not (E._mentions(answer, t) or E._mentions(answer, abs(y - t))):
        return False
    return any(E.mentions_kcal(sent, y) and not re.search(r"\bdeğil", sent.lower())
               for sent in re.split(r"(?<=[.!?\n])\s*", answer))


def end_to_end(model, ctx, first_output, mode, template):
    """Run the model's own call with the real tool code, feed the result back, get the final answer."""
    calls, ferr = E.parse_output(first_output, TI)
    row = {"calls": [{"name": n, "arguments": a} for n, a in calls], "format_hatasi": ferr}
    if ferr or not calls:
        return row
    msgs = list(ctx) + [{"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}]
    results = []
    for n, a in calls:
        try:
            r = calistir(n, a)
        except Exception as e:  # e.g. a value outside the schema range
            r = {"hata": f"{type(e).__name__}: {e}"}
        results.append(r)
        msgs.append({"role": "tool", "content": json.dumps(r, ensure_ascii=False)})
    row.update(results=results, final=generate(model, msgs, mode, template, max_tokens=500))
    return row


def e2e_metrics(row, ctx, gold):
    """Two separate results for one end-to-end run:
    calisti_ve_metin   the call ran without an error and the model wrote a text answer (after
                       kalori_hesapla: with the tool's calories and protein)
    istek_karsilandi   the user's request was met: right tool, every argument the user gave is in
                       the call with the right value, no invented values, and when the nutrition
                       plan is more than 10 % off the asked calories the answer says so
    """
    calls = [(c["name"], c["arguments"]) for c in row["calls"]]
    if row.get("format_hatasi") or not calls or "final" not in row:
        row.update(calisti_ve_metin=False, istek_karsilandi=False,
                   neden=row.get("format_hatasi") or "tool cagirmadi")
        row.pop("ok", None)
        return row
    msgs = list(ctx) + [{"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}]
    msgs += [{"role": "tool", "content": json.dumps(r, ensure_ascii=False)} for r in row["results"]]
    final = row["final"]
    fcalls, fferr = E.parse_output(final, TI)
    row["tool_hatasi"] = any(isinstance(r, dict) and "hata" in r for r in row["results"])
    row["final_metin"] = not fcalls and not fferr
    row["sonuc_aktarma"] = E.result_numbers_carried(msgs, final)
    row["icerik_aktarma"] = E.result_content_carried(msgs, final)
    gaps = [kcal_gap_mentioned(final, r) for (n, _), r in zip(calls, row["results"]) if n == "beslenme_plani_olustur"]
    row["kalori_farki_soylendi"] = next((g for g in gaps if g is not None), None)
    row["calisti_ve_metin"] = row["final_metin"] and not row["tool_hatasi"] and row["sonuc_aktarma"] is not False
    gold_c = E.gold_calls(gold)
    reasons = []
    if sorted(n for n, _ in calls) != sorted(n for n, _ in gold_c):
        reasons.append("yanlis tool")
    else:
        for n, a in gold_c:
            p = next(pa for pn, pa in calls if pn == n)
            if not E.args_cover_gold(p, a):
                reasons.append("arguman: " + ", ".join(f"{k}={p.get(k, '-')} (istenen {v})" for k, v in a.items()
                                                       if k not in p or E._norm(p[k]) != E._norm(v)))
    inv = [x for n, a in calls for x in E.invented_args(n, a, ctx, TI)]
    if inv:
        reasons.append("uydurma: " + ", ".join(inv))
    if row["sonuc_aktarma"] is False:
        reasons.append("kalori/protein sayilari dogru birimle aktarilmadi")
    if row["icerik_aktarma"] is False:
        reasons.append("tool sonucundaki hareket/yiyeceklerden hicbiri cevapta yok")
    if row["kalori_farki_soylendi"] is False:
        reasons.append("kalori farki soylenmedi")
    if not row["calisti_ve_metin"]:
        reasons.append("calismadi / metin yok")
    row["istek_karsilandi"] = not reasons
    row["karsilanmama_nedeni"] = reasons
    row.pop("ok", None)
    return row


def score_rows(rows, convs):
    """(Re)compute every score of a run from the saved outputs."""
    by_id = {c["id"]: c for c in convs}
    for row in rows:
        c = by_id[row["id"]]
        ctx, gold = E.build_turns(c)[-1]
        row["score"] = E.score_turn(gold, row["output"], TI, ctx)
        if "eksik_alanlar" in c:
            row["score"]["eksik_bilgi_istendi"] = (not row["score"]["pred_tool"] and not row["score"]["format_hatasi"]
                                                   and E.asks_for_missing(row["output"], c["eksik_alanlar"]))
        if "e2e" in row:
            e2e_metrics(row["e2e"], ctx, gold)
    return rows


def summarize_rows(rows):
    def group(key):
        g = {}
        for row in rows:
            g.setdefault(row[key] or "metin", []).append(row["score"])
        return {k: E.summarize(v) for k, v in g.items()}
    e2e = [r["e2e"] for r in rows if "e2e" in r]
    eksik = [r["score"]["eksik_bilgi_istendi"] for r in rows if "eksik_bilgi_istendi" in r["score"]]
    return {
        "toplam": E.summarize([r["score"] for r in rows]),
        "tool_bazinda": group("tool"),
        "tur_bazinda": group("tur"),
        "eksik_bilgi_istendi": f"{sum(eksik)}/{len(eksik)}",
        "e2e": {
            "n": len(e2e),
            "calisti_ve_metin": sum(r["calisti_ve_metin"] for r in e2e),
            "istek_karsilandi": sum(r["istek_karsilandi"] for r in e2e),
            "karsilanmayanlar": {r_id: r["e2e"]["karsilanmama_nedeni"] if "karsilanmama_nedeni" in r["e2e"] else [r["e2e"].get("neden")]
                                 for r_id, r in ((x["id"], x) for x in rows if "e2e" in x) if not r["e2e"]["istek_karsilandi"]},
            "sonuc_aktarma": [r["sonuc_aktarma"] for r in e2e if r.get("sonuc_aktarma") is not None],
            "kalori_farki_soylendi": [r["kalori_farki_soylendi"] for r in e2e if r.get("kalori_farki_soylendi") is not None],
        },
    }


def load_convs():
    return [json.loads(l) for l in (ROOT / "data" / "eval_senaryolar.jsonl").read_text(encoding="utf-8").splitlines() if l]


def rescore():
    """Score saved runs again with the current rules; the previous summary is kept under summary_history."""
    convs = load_convs()
    for p in sorted(OUT.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        old = d["summary"]
        hist = d.setdefault("summary_history", [])
        if not any(h.get("scorer") == old.get("scorer") for h in hist):
            hist.append({k: old[k] for k in ("scorer", "toplam", "tur_bazinda", "e2e") if k in old})
        score_rows(d["rows"], convs)
        d["summary"] = dict(old, scorer=E.SCORER_VERSION, rescored_from_saved_outputs=True, **summarize_rows(d["rows"]))
        for k in ("tool_bazinda", "tur_bazinda"):
            d["summary"][k] = summarize_rows(d["rows"])[k]
        p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        e = d["summary"]["e2e"]
        print(f"{p.stem}: e2e ran {e['calisti_ve_metin']}/{e['n']}, request met {e['istek_karsilandi']}/{e['n']}, "
              f"asked for missing info {d['summary']['eksik_bilgi_istendi']}")


def run(name, model, mode="chatml", template=None, system_file=None):
    if system_file:  # e.g. the app's system prompt instead of the one in the training data
        O.SYSTEM_PROMPT = (ROOT / system_file).read_text(encoding="utf-8").strip()
    convs = load_convs()
    t0, rows = time.time(), []
    for i, c in enumerate(convs, 1):
        ctx, gold = E.build_turns(c)[-1]
        out = generate(model, ctx, mode, template)
        row = {"id": c["id"], "tool": c["tool"], "tur": c["tur"], "user": ctx[-1]["content"] if ctx[-1]["role"] == "user" else "",
               "output": out}
        if c["tur"] in ("tam", "opsiyon"):
            row["e2e"] = end_to_end(model, ctx, out, mode, template)
        rows.append(row)
        print(f"\rscenario {i}/{len(convs)}", end="", flush=True)
    print()
    score_rows(rows, convs)
    summary = {
        "name": name, "model": model, "mode": mode, "scorer": E.SCORER_VERSION, "meta": eval_meta(model),
        "data": "data/eval_senaryolar.jsonl (AI-written, evaluation only)",
        "runtime": "ollama (GGUF q4_k_m), temperature 0, seed 42", "minutes": round((time.time() - t0) / 60, 1),
        "system_prompt": system_file or "training data (data/sohbetler.jsonl)",
        **summarize_rows(rows),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--rescore", action="store_true", help="score saved runs in results/scenarios again")
    ap.add_argument("--mode", default="chatml", choices=["chatml", "hf"])
    ap.add_argument("--template")
    ap.add_argument("--system-file", help="system prompt file, e.g. data/templates/system_prompt_app.txt")
    a = ap.parse_args()
    if a.rescore:
        rescore()
    else:
        run(a.name, a.model, a.mode, a.template, a.system_file)
