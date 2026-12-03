#!/usr/bin/env python3
"""
Copy of the hand-written test set with every tool result recomputed by the current
tool code (scripts/fitkoc_tools.py). The conversations and the gold tool calls stay
exactly as written; only the `tool` messages change. The original results in
data/sohbetler.jsonl were written by hand while the dataset was built, so 18 of 21
differ from what the app returns today; this copy matches what the app shows.

  python3 scripts/refresh_test_tools.py   ->  data/sohbetler_live_tools.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fitkoc_tools import calistir  # noqa: E402

src = ROOT / "data" / "sohbetler.jsonl"
dst = ROOT / "data" / "sohbetler_live_tools.jsonl"
changed = total = 0
with dst.open("w", encoding="utf-8") as out:
    for line in src.read_text(encoding="utf-8").splitlines():
        conv = json.loads(line)
        pending = []
        for m in conv["messages"]:
            if m["role"] == "assistant":
                pending += [c["function"] for c in m.get("tool_calls", [])]
            elif m["role"] == "tool":
                f = pending.pop(0)
                new = json.dumps(calistir(f["name"], f["arguments"]), ensure_ascii=False)
                total += 1
                changed += new != m["content"]
                m["content"] = new
        conv["not"] = "tool results recomputed with scripts/fitkoc_tools.py"
        out.write(json.dumps(conv, ensure_ascii=False) + "\n")
print(f"{dst.relative_to(ROOT)}: {total} tool results, {changed} changed")
