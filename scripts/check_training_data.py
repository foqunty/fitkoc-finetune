#!/usr/bin/env python3
"""
Data checks before the next training run (v4). Nothing here trains a model.

  python3 scripts/check_training_data.py            # leakage + split  (standard library)
  /path/to/python scripts/check_training_data.py --mask   # + token mask demo (needs jinja2 + tokenizers)

1. Leakage: are the test conversations (hand-written) or the evaluation scenarios
   (AI-written) copies or near-copies of training conversations? Exact user-message
   matches and character 3-gram Jaccard similarity of the user side of each
   conversation. Report: results/data_checks.json.
2. Validation split for v4: 10 % of the 277 synthetic conversations, picked by a stable
   hash of the id and balanced by which tools the conversation uses. Written to
   data/split_v4.json. The published v1-v3 runs trained on all 277.
3. Token mask demo (--mask): renders a training conversation with the Qwen3-Instruct
   chat template exactly like the notebook (empty <think> block removed), then marks
   the tokens that train_on_responses_only keeps in the loss. Written to
   docs/token_mask_demo.md.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INSTRUCTION_PART, RESPONSE_PART = "<|im_start|>user\n", "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"


def read(name):
    return [json.loads(l) for l in (DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------- leakage
def _fold(s):
    return re.sub(r"\s+", " ", s.lower().translate(str.maketrans("ıişçğüöâ", "iiscguoa"))).strip()


def user_text(conv):
    return _fold(" ".join(m["content"] for m in conv["messages"] if m["role"] == "user"))


def grams(s, n=3):
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def leakage(train, others):
    tr_msgs = {_fold(m["content"]) for c in train for m in c["messages"] if m["role"] == "user"}
    tr = [(c.get("id"), grams(user_text(c))) for c in train]
    rows = []
    for i, c in enumerate(others):
        g = grams(user_text(c))
        best_id, best = max(((tid, jaccard(g, tg)) for tid, tg in tr), key=lambda x: x[1])
        exact = [m["content"] for m in c["messages"] if m["role"] == "user" and _fold(m["content"]) in tr_msgs and len(m["content"]) > 15]
        rows.append({"conv": c.get("id", i), "en_benzer_train": best_id, "jaccard": round(best, 3), "ayni_mesaj": exact})
    rows.sort(key=lambda r: -r["jaccard"])
    return {"n": len(rows), "max_jaccard": rows[0]["jaccard"] if rows else None,
            "jaccard_0.5_ustu": sum(r["jaccard"] >= 0.5 for r in rows),
            "ayni_uzun_mesaj_iceren": sum(bool(r["ayni_mesaj"]) for r in rows), "en_benzer_5": rows[:5]}


def within_train_duplicates(train, thr=0.8):
    gs = [(c["id"], grams(user_text(c))) for c in train]
    pairs = []
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            s = jaccard(gs[i][1], gs[j][1])
            if s >= thr:
                pairs.append((gs[i][0], gs[j][0], round(s, 3)))
    return pairs


# ----------------------------------------------------------------- split
def tool_signature(conv):
    names = sorted({c["function"]["name"] for m in conv["messages"] for c in m.get("tool_calls", []) or []})
    return "+".join(names) or "metin"


def make_split(train, frac=0.10):
    by = {}
    for c in train:
        by.setdefault(tool_signature(c), []).append(c["id"])
    val = []
    for sig, ids in sorted(by.items()):
        ids = sorted(ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest())
        val += ids[:round(len(ids) * frac)]
    val = sorted(val)
    return {"not": "v4 proposal: validation = 10% of data/sentetik.jsonl per tool signature, stable sha256 order. "
                   "v1-v3 trained on all 277.",
            "val_ids": val, "train_ids": sorted(c["id"] for c in train if c["id"] not in set(val)),
            "val_tool_signatures": {s: sum(1 for i in val if i in set(ids)) for s, ids in sorted(by.items())}}


# ------------------------------------------------------------- token mask
def render_training_text(conv, template_path=DATA / "templates" / "qwen3_instruct_2507_chat_template.jinja", strip_think=True):
    """Same text as tokenizer.apply_chat_template(msgs, tools=..., tokenize=False) in the notebook."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: \
        json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    msgs = [dict(m, content=m.get("content") or "") for m in conv["messages"]]
    text = env.from_string(Path(template_path).read_text(encoding="utf-8")).render(
        messages=msgs, tools=conv["tools"], add_generation_prompt=False)
    return text.replace(THINK, "") if strip_think else text


def load_tokenizer():
    from tokenizers import Tokenizer
    d = Path(os.environ.get("FITKOC_TOKENIZER_DIR", "/tmp/tokcheck"))
    if (d / "tokenizer.json").exists():
        return Tokenizer.from_file(str(d / "tokenizer.json"))
    return Tokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")


def trained_spans(text, tok):
    """Character spans kept in the loss by train_on_responses_only: from the end of every
    assistant marker to the start of the next user marker (tool results sit in user turns)."""
    enc = tok.encode(text, add_special_tokens=False)
    ids, offs = enc.ids, enc.offsets
    resp = tok.encode(RESPONSE_PART, add_special_tokens=False).ids
    inst = tok.encode(INSTRUCTION_PART, add_special_tokens=False).ids
    labels, on, i = [False] * len(ids), False, 0
    while i < len(ids):
        if ids[i:i + len(resp)] == resp:
            on, i = True, i + len(resp)
            continue
        if ids[i:i + len(inst)] == inst:
            on = False
        labels[i] = on
        i += 1
    spans, start = [], None
    for k, (lab, (a, b)) in enumerate(zip(labels, offs)):
        if lab and start is None:
            start = a
        if not lab and start is not None:
            spans.append((start, offs[k - 1][1]))
            start = None
    if start is not None:
        spans.append((start, offs[-1][1]))
    return spans, sum(labels), len(ids)


def mask_demo(train, out=ROOT / "docs" / "token_mask_demo.md"):
    tok = load_tokenizer()
    conv = next(c for c in train if any(m.get("tool_calls") for m in c["messages"]) and len(c["messages"]) <= 8)
    raw = render_training_text(conv, strip_think=False)
    text = render_training_text(conv)
    spans, n_train, n_all = trained_spans(text, tok)
    marked, last = [], 0
    for a, b in spans:
        marked += [text[last:a], "⟦", text[a:b], "⟧"]
        last = b
    marked.append(text[last:])
    shown = "".join(marked)
    shown = re.sub(r"<tools>\n.*?\n</tools>", "<tools>\n…4 tool schemas…\n</tools>", shown, flags=re.S)
    out.write_text(
        "# Which tokens are trained (token mask demo)\n\n"
        "Generated by `scripts/check_training_data.py --mask` with the Qwen3-4B-Instruct-2507 tokenizer and chat template, "
        "rendered exactly like the training notebook (`apply_chat_template`, empty `<think>` block removed, no packing).\n\n"
        f"Conversation `{conv['id']}`: **{n_train} of {n_all} tokens ({100 * n_train / n_all:.0f} %) are in the loss**, "
        "marked with ⟦ ⟧ below. The system prompt, tool schemas, user messages and `<tool_response>` blocks are context only; "
        "the model learns its own text answers and `<tool_call>` blocks (plus the `<|im_end|>` that ends them).\n\n"
        f"Before the v3 fix the template added `<think>\\n\\n</think>\\n\\n` in front of the last answer: "
        f"{raw.count('<think>')} block(s) in this conversation's raw rendering, 0 after the fix.\n\n"
        "```text\n" + shown + "\n```\n", encoding="utf-8")
    return {"conv": conv["id"], "trained_tokens": n_train, "all_tokens": n_all, "file": str(out.relative_to(ROOT))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", action="store_true")
    a = ap.parse_args()
    train, test, scen = read("sentetik.jsonl"), read("sohbetler.jsonl"), read("eval_senaryolar.jsonl")
    report = {
        "train": len(train), "test": len(test), "senaryo": len(scen),
        "test_vs_train": leakage(train, test),
        "senaryo_vs_train": leakage(train, scen),
        "train_ici_0.8_ustu_cift": within_train_duplicates(train),
    }
    split = make_split(train)
    (DATA / "split_v4.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    report["split_v4"] = {"train": len(split["train_ids"]), "val": len(split["val_ids"]), "val_tools": split["val_tool_signatures"]}
    if a.mask:
        report["mask_demo"] = mask_demo(train)
    (ROOT / "results" / "data_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
