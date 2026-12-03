#!/usr/bin/env python3
"""
Base vs fine-tuned evaluation with Ollama (Task 3) — the same way Week 4 ran
local models, and with the same GGUF files the app uses. Standard library only.

  python3 scripts/eval_ollama.py --name qwen-base --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M
  python3 scripts/eval_ollama.py --name qwen-ft   --model hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M
  python3 scripts/eval_ollama.py --table            # base vs FT table from results/ollama/*/summary.json

1. Tool-call test: every assistant turn of the 30 hand-written test conversations.
   The prompt is the Qwen3 chat format with the FitKoç system prompt and the 4 tool
   schemas, rendered exactly like the app does (raw mode). Scored by eval_toolcall.py.
2. Week 4 benchmark (150 questions, prompt v1 as a single user turn without system prompt,
   temperature 0, 400 tokens, seed 42 — the Week 4 settings; raw ChatML), scored with the Week 4 scoring code.
   Format errors (empty, tool call instead of a summary, > 6 sentences) are counted
   separately.

Per-answer files contain text from the hidden Week 4 set, so they are written to
results/ollama/private/ (git-ignored); only the summaries are committed.
"""
import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os
# Week 4 benchmark checkout (scoring code + hidden questions). Only needed for the benchmark part;
# the tool-call test runs without it (--tool-only).
WEEK4 = Path(os.environ.get("WEEK4_DIR", Path.home() / "Desktop" / "NEXA-Week4" / "nexa-week4" / "benchmark"))
OUT = ROOT / "results" / "ollama"
sys.path[:0] = [str(ROOT / "scripts"), str(WEEK4 / "scripts")]

import eval_toolcall as ET  # noqa: E402
from run_meta import eval_meta  # noqa: E402

OLLAMA = "http://localhost:11434"
SYSTEM_PROMPT = json.loads((ROOT / "data" / "sohbetler.jsonl").read_text(encoding="utf-8").splitlines()[0])["messages"][0]["content"]


def post(path, payload, timeout=600):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _j(x):
    return json.dumps(x, ensure_ascii=False)


def render_qwen(messages, tools):
    """Same prompt text as the app (fitkoc-app/backend/app/llm.py)."""
    out = ["<|im_start|>system\n" + SYSTEM_PROMPT + "\n\n"
           "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"]
    out += ["\n" + _j(t) for t in tools]
    out.append("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
               "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
               "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
    msgs = [m for m in messages if m["role"] != "system"]
    for i, m in enumerate(msgs):
        if m["role"] == "user":
            out.append(f"<|im_start|>user\n{m['content']}<|im_end|>\n")
        elif m["role"] == "assistant":
            text = "<|im_start|>assistant\n" + (m.get("content") or "")
            for k, c in enumerate(m.get("tool_calls", [])):
                f = c["function"]
                if k > 0 or m.get("content"):
                    text += "\n"
                text += "<tool_call>\n" + _j({"name": f["name"], "arguments": f["arguments"]}) + "\n</tool_call>"
            out.append(text + "<|im_end|>\n")
        elif m["role"] == "tool":
            first = i == 0 or msgs[i - 1]["role"] != "tool"
            last = i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool"
            out.append(("<|im_start|>user" if first else "") + "\n<tool_response>\n" + m["content"] + "\n</tool_response>"
                       + ("<|im_end|>\n" if last else ""))
    out.append("<|im_start|>assistant\n")
    return "".join(out)


def gen_raw(model, prompt, max_tokens=300):
    j = post("/api/generate", {"model": model, "prompt": prompt, "raw": True, "stream": False,
                               "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": max_tokens,
                                           "stop": ["<|im_end|>"]}})
    return j["response"]


def gen_chat(model, text, max_tokens=400):
    """Week 4 prompt as a single user turn, no system prompt (same as Week 4). Raw ChatML so the
    base and fine-tuned GGUF get byte-identical prompts, whatever template Ollama attached."""
    return gen_raw(model, f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n", max_tokens)


def split_parallel_calls(msgs):
    """Llama 3.2's template allows one tool call per assistant message (same split as in training)."""
    out, i = [], 0
    while i < len(msgs):
        m = msgs[i]
        calls = m.get("tool_calls") or []
        if m["role"] == "assistant" and len(calls) > 1:
            for k, (c, r) in enumerate(zip(calls, msgs[i + 1:i + 1 + len(calls)])):
                out += [{"role": "assistant", "content": (m.get("content") or "") if k == 0 else "", "tool_calls": [c]}, r]
            i += 1 + len(calls)
        else:
            out.append(m)
            i += 1
    return out


_HF_TEMPLATE = None


def render_hf(messages, tools, template_path):
    """Render with the model's own Hugging Face chat template (the one used in training).
    Needs jinja2 (pip install jinja2); only used for --mode hf."""
    global _HF_TEMPLATE
    import datetime
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    if _HF_TEMPLATE is None:
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: \
            json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
        _HF_TEMPLATE = env.from_string(Path(template_path).read_text(encoding="utf-8"))
    msgs = split_parallel_calls([dict(m, content=m.get("content") or "") for m in messages])
    return _HF_TEMPLATE.render(messages=msgs, tools=tools, add_generation_prompt=True, bos_token="<|begin_of_text|>")


def gen_hf(model, prompt, max_tokens=300):
    j = post("/api/generate", {"model": model, "prompt": prompt, "raw": True, "stream": False,
                               "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": max_tokens,
                                           "stop": ["<|eot_id|>", "<|eom_id|>"]}})
    return j["response"]


def chat_tool(model, ctx, tools):
    """Native Ollama tool calling (for Llama: the model's own chat template renders the tools).
    Tool calls are turned back into <tool_call> text so the same scorer applies."""
    msgs = []
    for m in ctx:
        if m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({"role": "assistant", "content": m.get("content") or "",
                         "tool_calls": [{"function": c["function"]} for c in m["tool_calls"]]})
        else:
            msgs.append({"role": m["role"], "content": m.get("content") or ""})
    j = post("/api/chat", {"model": model, "stream": False, "messages": msgs, "tools": tools,
                           "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 300}})
    msg = j["message"]
    calls = msg.get("tool_calls") or []
    if calls:
        return "\n".join("<tool_call>\n" + _j({"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})})
                         + "\n</tool_call>" for c in calls)
    return msg.get("content") or ""


def chat_plain(model, text, max_tokens=400):
    j = post("/api/chat", {"model": model, "stream": False, "messages": [{"role": "user", "content": text}],
                           "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens}})
    return j["message"]["content"]


def format_error(ans):
    a = (ans or "").strip()
    if not a:
        return "bos_cevap"
    if "<tool_call>" in a or re.match(r'^\s*\{\s*"name"', a):
        return "tool_call_cikti"
    if len([s for s in re.split(r"(?<=[.!?])\s+", a) if s.strip()]) > 6:
        return "uzun_cevap"
    return None


VKEY = "_v2_3"  # summary.json key suffix of the current scorer; "_v2_2", "_v2_1", "_v2" (and no suffix = v1) are kept as history


def load_turns(test_file, limit=None):
    convs = [json.loads(l) for l in (ROOT / test_file).read_text(encoding="utf-8").splitlines() if l]
    # scenario files mark "sadece_son_turn": earlier assistant turns there are only context
    return [t for c in convs for t in (ET.build_turns(c)[-1:] if c.get("sadece_son_turn") else ET.build_turns(c))][:limit]


def score_outputs(name, key, turns, outs, tool_index):
    """Score with eval_toolcall (scorer v2) and write the human-review sheet for text answers.
    A filled sheet (column "uygun": e/h) at results/ollama/review/<name>_<key>.csv is read back."""
    res = [ET.score_turn(g, o, tool_index, ctx) for (ctx, g), o in zip(turns, outs)]
    rev_dir = OUT / "private" / "review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    sheet = rev_dir / f"{name}_{key}.csv"
    review = ET.load_review(str(sheet)) if sheet.exists() else {}
    if not review:  # never overwrite a sheet a person has started to fill
        rows = ET.review_rows(turns, outs, res)
        with sheet.open("w", newline="", encoding="utf-8-sig") as f:  # BOM: Turkish letters open right in Excel/Numbers
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with (OUT / "private" / f"{name}_{key}_scores{VKEY}.jsonl").open("w", encoding="utf-8") as f:
        for r in res:
            f.write(_j(r) + "\n")
    return ET.summarize(res, review)


def rescore():
    """Score the saved raw outputs again with the current scorer, without running any model."""
    tools = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
    tool_index = {t["function"]["name"]: t["function"] for t in tools}
    for p in sorted(OUT.glob("*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        for key in ("tool_call", "tool_call_live_tools"):
            raw = OUT / "private" / f"{s['name']}_{key}.jsonl"
            if not raw.exists() or key not in s:
                continue
            rows = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l]
            turns = load_turns(s.get(key + "_test_file", "data/sohbetler.jsonl"))
            assert len(rows) == len(turns), (raw, len(rows), len(turns))
            for r, (ctx, g) in zip(rows, turns):  # outputs are stored in turn order; check it
                assert r["gold"] == g, raw
            s[key + VKEY] = score_outputs(s["name"], key, turns, [r["output"] for r in rows], tool_index)
            s[key + VKEY + "_mode"] = s.get(key + "_mode", s.get("mode", "chatml"))
            s[key + VKEY + "_test_file"] = s.get(key + "_test_file", "data/sohbetler.jsonl")
            s[key + VKEY + "_meta"] = dict(eval_meta(s["model"]), note="rescored from saved raw outputs; generated on 2026-12-03 with the same model digest")
            print(s["name"], key, "rescored")
        p.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def run(name, model, limit=None, mode="chatml", template=None, tool_only=False,
        test_file="data/sohbetler.jsonl", key="tool_call"):
    tools = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
    tool_index = {t["function"]["name"]: t["function"] for t in tools}
    turns = load_turns(test_file, limit)

    d, priv = OUT / name, OUT / "private"
    d.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    outs = []
    for i, (ctx, _) in enumerate(turns, 1):
        if mode == "chatml":
            outs.append(gen_raw(model, render_qwen(ctx, tools)))
        elif mode == "hf":
            outs.append(gen_hf(model, render_hf(ctx, tools, template)))
        else:
            outs.append(chat_tool(model, ctx, tools))
        print(f"\rtool {i}/{len(turns)}", end="", flush=True)
    print()
    with (priv / f"{name}_{key}.jsonl").open("w", encoding="utf-8") as f:
        for (ctx, g), o in zip(turns, outs):
            f.write(_j({"user": next((m["content"] for m in reversed(ctx) if m["role"] == "user"), ""), "gold": g, "output": o}) + "\n")
    tool_summary = score_outputs(name, key, turns, outs, tool_index)

    if tool_only:  # keep the Week 4 benchmark part of an earlier run, if any
        f = d / "summary.json"
        old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"name": name, "model": model}
        old[key + VKEY] = tool_summary
        old[key + VKEY + "_mode"] = mode
        old[key + VKEY + "_test_file"] = test_file
        old[key + VKEY + "_meta"] = eval_meta(model)
        old[key + VKEY + "_system_prompt"] = SYSTEM_PROMPT[:40] + "..."
        f.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(tool_summary, ensure_ascii=False, indent=1))
        return

    if not (WEEK4 / "scripts" / "puanla.py").exists():
        sys.exit(f"Week 4 benchmark not found at {WEEK4}. Set WEEK4_DIR, or use --tool-only.")
    import ortak
    import puanla
    questions = (ortak.oku(WEEK4 / "data" / "sorular_insan.csv") + ortak.oku(WEEK4 / "data" / "sorular_ai.csv"))[:limit]
    rows = []
    for i, q in enumerate(questions, 1):
        a = gen_chat(model, ortak.istem(q["soru"])) if mode == "chatml" else chat_plain(model, ortak.istem(q["soru"]))  # Week 4: plain user prompt
        r = puanla.puanla_satir(q, a)
        r.update(soru_id=q["id"], kaynak=q["kaynak"], zorluk=q["zorluk"], format_hatasi=format_error(a), cevap=a)
        rows.append(r)
        print(f"\rbench {i}/{len(questions)}", end="", flush=True)
    print()
    with (priv / f"{name}_bench.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n, fe = len(rows), [r["format_hatasi"] for r in rows if r["format_hatasi"]]
    bench_summary = {
        "n": n,
        "dogruluk_%": round(100 * sum(r["dogru_mu"] for r in rows) / n, 1),
        "olgu_ort": round(sum(r["olgu_bulunan"] for r in rows) / n, 2),
        "uydurma_sayi_%": round(100 * sum(bool(r["halu_sayi"]) for r in rows) / n, 1),
        "uydurma_isim_%": round(100 * sum(bool(r["halu_ad"]) for r in rows) / n, 1),
        "format_hatasi": len(fe),
        "format_hatasi_turleri": {x: fe.count(x) for x in sorted(set(fe))},
        "dogruluk_format_haric_%": round(100 * sum(r["dogru_mu"] for r in rows if not r["format_hatasi"]) / max(1, n - len(fe)), 1),
    }
    summary = {"name": name, "model": model, "mode": mode, "runtime": "ollama (GGUF q4_k_m), temperature 0, seed 42",
               "minutes": round((time.time() - t0) / 60, 1), "tool_call" + VKEY: tool_summary, "week4_benchmark": bench_summary}
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def table():
    """results/ollama/table.md: scorer v2 tables first, scorer v1 tables below as history.
    The two scorers measure different things, so their numbers are never put in one table."""
    sums = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/summary.json"))]
    sets = (("tool_call", "hand-written test set, tool results as written"),
            ("tool_call_live_tools", "same conversations, tool results from the current tool code"))
    out = ["## Scorer v2.3 (2026-12-03)\n\nv2.1 = v2 plus: a request without \"?\" (\"boyunu ve kilonu yaz\") counts as a "
           "follow-up question. v2.2: result carried needs the calories written as calories and the protein as grams "
           "(\"134 kalori, 2350 g protein\" no longer counts). v2.3: an answer that also recommends other calories or protein (more than 10 % off) does not count. Older numbers stay in summary.json (keys *_v2_2, *_v2_1, *_v2). "
           "Text answers are not scored automatically (see metin_incelenen). "
           "Lenient arguments: a left-out optional field is not an error. Invented: model calls with a value "
           "nobody gave. Result carried: answers after kalori_hesapla that repeat its calories and protein."]
    head2 = ("| model | right tool % | right args % (strict) | right args % (lenient) | missed calls | unnecessary calls "
             "| no tool on text turns % | follow-up question % | calls with invented values | result carried % "
             "| format errors |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for key, title in sets:
        rows = [head2]
        for s in sums:
            t = s.get(key + VKEY)
            if t:
                rows.append(f"| {s['name']} | {t['tool_dogru_%']} | {t['arguman_%']} | {t['arguman_esnek_%']} | "
                            f"{t['kacan_cagri']}/{t['tool_gereken_turn']} | {t['gereksiz_cagri']}/{t['tool_gerekmeyen_turn']} | "
                            f"{t['arac_cagirmadi_%']} | {t['takip_sorusu_%']} | {t['uydurma_arguman']}/{t['modelin_cagri_yaptigi_turn']} | "
                            f"{t['sonuc_aktarma_%']} ({t['sonuc_aktarma_turn']} turns) | {t['format_hatasi']} |")
        out.append(f"**{title}**\n\n" + "\n".join(rows))
    out.append("## Scorer v1 (history, as published on 2026-12-03 morning)\n\n"
               "v1 did not check schema ranges and counted every text answer without a tool call as correct.")
    head1 = ("| model | Week 4 bench % | right tool % | right arguments % | unnecessary calls | missed calls "
             "| follow-up question % | format errors (tool) |\n|---|---|---|---|---|---|---|---|")
    for key, title in sets:
        rows = [head1]
        for s in sums:
            t, b = s.get(key), s.get("week4_benchmark", {})
            if t:
                rows.append(f"| {s['name']} | {b.get('dogruluk_%', '–')} | {t['tool_dogru_%']} | {t['arguman_%']} | "
                            f"{t['gereksiz_cagri']}/{t['tool_gerekmeyen_turn']} | {t['kacan_cagri']}/{t['tool_gereken_turn']} | "
                            f"{t.get('takip_sorusu_%', '–')} | {t['format_hatasi']} |")
        out.append(f"**{title}**\n\n" + "\n".join(rows))
    text = "\n\n".join(out)
    (OUT / "table.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, help="only the first N turns/questions (smoke test)")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="score saved raw outputs again with the current scorer")
    ap.add_argument("--mode", default="chatml", choices=["chatml", "chat", "hf"],
                    help="chatml: raw Qwen prompt; hf: raw prompt from the model's HF chat template (--template); "
                         "chat: Ollama chat API (benchmark part always uses the plain user prompt)")
    ap.add_argument("--template", help="HF chat template file for --mode hf")
    ap.add_argument("--tool-only", action="store_true", help="run only the tool-call test (no Week 4 checkout needed)")
    ap.add_argument("--test", default="data/sohbetler.jsonl", help="test conversations (JSONL)")
    ap.add_argument("--key", default="tool_call", help="summary.json key for this tool-call result")
    ap.add_argument("--system-file", help="system prompt file instead of the training one, e.g. "
                                          "data/templates/system_prompt_app.txt (v4 is trained with it)")
    a = ap.parse_args()
    if a.system_file:
        SYSTEM_PROMPT = (ROOT / a.system_file).read_text(encoding="utf-8").strip()
    if a.rescore:
        rescore()
        table()
    elif a.table:
        table()
    else:
        run(a.name, a.model, a.limit, a.mode, a.template, a.tool_only, a.test, a.key)
