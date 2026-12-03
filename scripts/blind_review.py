#!/usr/bin/env python3
"""
Blind side-by-side review of base Qwen vs FitCoach v3 on the 79 text turns (standard library only).

  python3 scripts/blind_review.py make    -> results/ollama/private/review/kor_ab_qwen.csv (+ key file)
  python3 scripts/blind_review.py score   -> preference and "fitting" counts per model, after the sheet is filled

Each row shows the conversation and two answers, A and B. Which one is the base model is random per row
(fixed seed) and is kept in a separate key file, so the person filling the sheet does not see model names.
The coach answer written by hand is left out on purpose: the question is "which answer is better here?".
Columns to fill: tercih (A, B or =), A_uygun and B_uygun (e/h), not (optional).
The sheet contains test conversations, so it stays in the git-ignored private folder.
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "results" / "ollama" / "private" / "review"
SRC = {"base": REV / "qwen3-4b-base_tool_call_live_tools.csv", "v3": REV / "qwen3-4b-fitkoc_tool_call_live_tools.csv"}
SHEET, KEY = REV / "kor_ab_qwen.csv", REV / "kor_ab_qwen_anahtar.json"
COLS = ["turn", "onceki_koc", "kullanici", "tool_sonucu_var", "cevap_A", "cevap_B", "tercih", "A_uygun", "B_uygun", "not"]


def read(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))


def make():
    if SHEET.exists() and any(r["tercih"].strip() for r in read(SHEET)):
        sys.exit(f"{SHEET.name} is already being filled; not overwritten")
    missing = [p.name for p in SRC.values() if not p.exists()]
    if missing:  # the review sheets hold test conversations and are not in git
        sys.exit("missing " + ", ".join(missing) + ". Run both models first (Ollama only):\n"
                 "  python3 scripts/eval_ollama.py --name qwen3-4b-base --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --tool-only --test data/sohbetler_live_tools.jsonl --key tool_call_live_tools\n"
                 "  python3 scripts/eval_ollama.py --name qwen3-4b-fitkoc --model hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M --tool-only --test data/sohbetler_live_tools.jsonl --key tool_call_live_tools")
    base, v3 = read(SRC["base"]), read(SRC["v3"])
    assert [r["turn"] for r in base] == [r["turn"] for r in v3], "the two sheets must cover the same turns"
    rng, rows, key = random.Random(42), [], {}
    for b, f in zip(base, v3):
        a_is = rng.choice(["base", "v3"])
        ans = {"base": b["model_cevabi"], "v3": f["model_cevabi"]}
        rows.append({"turn": b["turn"], "onceki_koc": b["onceki_koc"], "kullanici": b["kullanici"],
                     "tool_sonucu_var": b["tool_sonucu_var"], "cevap_A": ans[a_is],
                     "cevap_B": ans["v3" if a_is == "base" else "base"], "tercih": "", "A_uygun": "", "B_uygun": "", "not": ""})
        key[b["turn"]] = a_is
    with SHEET.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    KEY.write_text(json.dumps({"A_hangisi": key}, indent=1), encoding="utf-8")
    print(f"{len(rows)} rows -> {SHEET.relative_to(ROOT)} (key: {KEY.name})")


def score():
    key = json.loads(KEY.read_text(encoding="utf-8"))["A_hangisi"]
    pref = {"base": 0, "v3": 0, "=": 0}
    fit = {"base": [0, 0], "v3": [0, 0]}
    done = 0
    for r in read(SHEET):
        a = key[r["turn"]]
        b = "v3" if a == "base" else "base"
        t = r["tercih"].strip().upper()
        if t in ("A", "B", "="):
            done += 1
            pref[{"A": a, "B": b, "=": "="}[t]] += 1
        for col, model in (("A_uygun", a), ("B_uygun", b)):
            v = r[col].strip().lower()
            if v in ("e", "h"):
                fit[model][1] += 1
                fit[model][0] += v == "e"
    out = {"filled_rows": f"{done}/{len(key)}", "preferred": pref,
           "fitting": {m: f"{e}/{n}" for m, (e, n) in fit.items()}}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "ollama" / "blind_review_qwen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
