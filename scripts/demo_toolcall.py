#!/usr/bin/env python3
"""
Terminal demo of one full tool-calling turn, the same loop as the app:
user message -> model's <tool_call> -> real tool code -> model's final answer.
Nothing is edited: every line printed is model output or tool output.

  python3 scripts/demo_toolcall.py "Erkeğim, 25 yaşındayım, ..."
  python3 scripts/demo_toolcall.py --model fitkoc "..."
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_ollama as O  # noqa: E402
import eval_toolcall as E  # noqa: E402
from fitkoc_tools import calistir  # noqa: E402

TOOLS = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
TI = {t["function"]["name"]: t["function"] for t in TOOLS}
B, DIM, CYAN, GREEN, YEL, END = "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[33m", "\033[0m"


def main(model, text, max_rounds=4):
    msgs = [{"role": "user", "content": text}]
    print(f"{B}Kullanıcı:{END} {text}\n")
    for _ in range(max_rounds):
        out = O.gen_raw(model, O.render_qwen(msgs, TOOLS), max_tokens=500).strip()
        calls, err = E.parse_output(out, TI)
        if err or not calls:
            print(f"{B}{GREEN}FitCoach:{END} {out}")
            return
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
        for n, a in calls:
            print(f"{B}{CYAN}tool çağrısı →{END} {n}")
            print(f"{CYAN}{json.dumps(a, ensure_ascii=False, indent=2)}{END}")
            r = calistir(n, a)
            print(f"{B}{YEL}tool sonucu ←{END} {YEL}{json.dumps(r, ensure_ascii=False)}{END}\n")
            msgs.append({"role": "tool", "content": json.dumps(r, ensure_ascii=False)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default="hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M")
    a = ap.parse_args()
    main(a.model, a.text)
