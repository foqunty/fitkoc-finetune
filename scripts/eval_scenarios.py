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
   back, and the model writes the final answer. Checked: the call runs without an
   error, the final answer is text, and after kalori_hesapla the answer repeats the
   calories and protein; after beslenme_plani_olustur, whether the answer mentions it
   when the plan's approximate calories differ from the target by more than 10 %.

The scenarios are not secret, so all outputs are written to results/scenarios/<name>.json.
"""
import argparse
import json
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
    """True/False when the plan's approximate calories are >10 % off the target, else None."""
    if not isinstance(result, dict) or "hedef_kalori" not in result or "yaklasik_kalori" not in result:
        return None
    t, y = result["hedef_kalori"], result["yaklasik_kalori"]
    if abs(y - t) <= 0.10 * t:
        return None
    return E._mentions(answer, y)


def end_to_end(model, ctx, first_output, mode, template):
    calls, ferr = E.parse_output(first_output, TI)
    row = {"calls": [{"name": n, "arguments": a} for n, a in calls], "format_hatasi": ferr}
    if ferr or not calls:
        row["ok"] = False
        row["neden"] = ferr or "tool cagirmadi"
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
    final = generate(model, msgs, mode, template, max_tokens=500)
    fcalls, fferr = E.parse_output(final, TI)
    row.update(results=results, final=final)
    errors = [r for r in results if isinstance(r, dict) and "hata" in r]
    row["tool_hatasi"] = bool(errors)
    row["final_metin"] = not fcalls and not fferr
    row["sonuc_aktarma"] = E.result_numbers_carried(msgs, final)
    gaps = [kcal_gap_mentioned(final, r) for n, r in zip([c[0] for c in calls], results) if n == "beslenme_plani_olustur"]
    row["kalori_farki_soylendi"] = next((g for g in gaps if g is not None), None)
    row["ok"] = row["final_metin"] and not row["tool_hatasi"] and row["sonuc_aktarma"] is not False
    return row


def run(name, model, mode="chatml", template=None):
    convs = [json.loads(l) for l in (ROOT / "data" / "eval_senaryolar.jsonl").read_text(encoding="utf-8").splitlines() if l]
    t0, rows = time.time(), []
    for i, c in enumerate(convs, 1):
        ctx, gold = E.build_turns(c)[-1]
        out = generate(model, ctx, mode, template)
        r = E.score_turn(gold, out, TI, ctx)
        row = {"id": c["id"], "tool": c["tool"], "tur": c["tur"], "user": ctx[-1]["content"] if ctx[-1]["role"] == "user" else "",
               "output": out, "score": r}
        if c["tur"] in ("tam", "opsiyon"):
            row["e2e"] = end_to_end(model, ctx, out, mode, template)
        rows.append(row)
        print(f"\rscenario {i}/{len(convs)}", end="", flush=True)
    print()

    def group(key):
        g = {}
        for row in rows:
            g.setdefault(row[key] or "metin", []).append(row["score"])
        return {k: E.summarize(v) for k, v in g.items()}

    e2e = [r["e2e"] for r in rows if "e2e" in r]
    summary = {
        "name": name, "model": model, "mode": mode, "scorer": E.SCORER_VERSION, "meta": eval_meta(model),
        "data": "data/eval_senaryolar.jsonl (AI-written, evaluation only)",
        "runtime": "ollama (GGUF q4_k_m), temperature 0, seed 42", "minutes": round((time.time() - t0) / 60, 1),
        "toplam": E.summarize([r["score"] for r in rows]),
        "tool_bazinda": group("tool"),
        "tur_bazinda": group("tur"),
        "e2e": {
            "n": len(e2e),
            "ok": sum(r["ok"] for r in e2e),
            "tool_calisti": sum(not r.get("format_hatasi") and bool(r["calls"]) and not r.get("tool_hatasi") for r in e2e),
            "final_metin": sum(bool(r.get("final_metin")) for r in e2e),
            "sonuc_aktarma": [r["sonuc_aktarma"] for r in e2e if r.get("sonuc_aktarma") is not None],
            "kalori_farki_soylendi": [r["kalori_farki_soylendi"] for r in e2e if r.get("kalori_farki_soylendi") is not None],
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="chatml", choices=["chatml", "hf"])
    ap.add_argument("--template")
    a = ap.parse_args()
    run(a.name, a.model, a.mode, a.template)
