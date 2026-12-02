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
WEEK4 = Path.home() / "Desktop" / "NEXA-Week4" / "nexa-week4" / "benchmark"
OUT = ROOT / "results" / "ollama"
sys.path[:0] = [str(ROOT / "scripts"), str(WEEK4 / "scripts")]

import eval_toolcall as ET  # noqa: E402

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


def format_error(ans):
    a = (ans or "").strip()
    if not a:
        return "bos_cevap"
    if "<tool_call>" in a or re.match(r'^\s*\{\s*"name"', a):
        return "tool_call_cikti"
    if len([s for s in re.split(r"(?<=[.!?])\s+", a) if s.strip()]) > 6:
        return "uzun_cevap"
    return None


def run(name, model, limit=None):
    import ortak
    import puanla
    tools = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
    tool_index = {t["function"]["name"]: t["function"] for t in tools}
    convs = [json.loads(l) for l in (ROOT / "data" / "sohbetler.jsonl").read_text(encoding="utf-8").splitlines() if l]
    turns = [t for c in convs for t in ET.build_turns(c)][:limit]
    questions = (ortak.oku(WEEK4 / "data" / "sorular_insan.csv") + ortak.oku(WEEK4 / "data" / "sorular_ai.csv"))[:limit]

    d, priv = OUT / name, OUT / "private"
    d.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    outs = []
    for i, (ctx, _) in enumerate(turns, 1):
        outs.append(gen_raw(model, render_qwen(ctx, tools)))
        print(f"\rtool {i}/{len(turns)}", end="", flush=True)
    print()
    res = [ET.score_turn(g, o, tool_index) for (_, g), o in zip(turns, outs)]
    tool_summary = ET.summarize(res)
    with (priv / f"{name}_tool.jsonl").open("w", encoding="utf-8") as f:
        for (ctx, g), o, r in zip(turns, outs, res):
            f.write(_j({"user": next((m["content"] for m in reversed(ctx) if m["role"] == "user"), ""), "gold": g, "output": o, "score": r}) + "\n")

    rows = []
    for i, q in enumerate(questions, 1):
        a = gen_chat(model, ortak.istem(q["soru"]))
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
    summary = {"name": name, "model": model, "runtime": "ollama (GGUF q4_k_m), temperature 0, seed 42",
               "minutes": round((time.time() - t0) / 60, 1), "tool_call": tool_summary, "week4_benchmark": bench_summary}
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def table():
    rows = ["| model | Week 4 bench % | format errors (bench) | right tool % | right arguments % | unnecessary calls | missed calls | format errors (tool) |",
            "|---|---|---|---|---|---|---|---|"]
    for p in sorted(OUT.glob("*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        b, t = s["week4_benchmark"], s["tool_call"]
        rows.append(f"| {s['name']} | {b['dogruluk_%']} | {b['format_hatasi']} | {t['tool_dogru_%']} | {t['arguman_%']} | "
                    f"{t['gereksiz_cagri']}/{t['tool_gerekmeyen_turn']} | {t['kacan_cagri']}/{t['tool_gereken_turn']} | {t['format_hatasi']} |")
    text = "\n".join(rows)
    (OUT / "table.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, help="only the first N turns/questions (smoke test)")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        table()
    else:
        run(a.name, a.model, a.limit)
