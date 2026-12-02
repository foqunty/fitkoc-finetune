#!/usr/bin/env python3
"""Generates notebooks/fitkoc_eval.ipynb — base vs fine-tuned evaluation (Task 3).

  python3 notebooks/make_eval_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# FitKoç — base vs fine-tuned evaluation (Task 3)

Same prompts and settings (greedy decoding) for the base model and the fine-tuned model (base + LoRA), each loaded on its own.

1. **Tool-call test** on the 30 hand-written test conversations (every assistant turn is one case):
   right tool %, right arguments %, missed and unnecessary calls, format errors counted separately.
2. **Week 4 benchmark** (Turkish summary + hallucination, 150 questions, prompt `v1`), scored with the
   Week 4 scoring code. Format errors (empty answer, a tool call instead of a summary, more than 6 sentences) are counted separately.

Needs the `HF_TOKEN` secret (read access to the gated datasets, write access to upload the summary).
""")

code("""
MODEL = globals().get("MODEL", "qwen")   # "qwen" | "llama" | "gemma"
HF_USER = "foqunty"
BASES = {"qwen": "unsloth/Qwen3-4B-Instruct-2507", "llama": "unsloth/Llama-3.2-3B-Instruct", "gemma": "unsloth/gemma-4-E4B-it"}
BASE_MODEL = BASES[MODEL]
LORA_REPO = f"{HF_USER}/fitkoc-{MODEL}-lora"
MAX_SEQ_LENGTH = 4096
""")

code("""
%%capture
!pip install unsloth
""")

code("""
import os, json, re, sys, time, urllib.request
from google.colab import userdata
HF_TOKEN = userdata.get("HF_TOKEN")
os.environ["HF_TOKEN"] = HF_TOKEN

# evaluation code: tool-call scorer from this repo, scorer of the Week 4 benchmark
os.makedirs("bench/scripts", exist_ok=True)
for url, dst in [
    ("https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/scripts/eval_toolcall.py", "eval_toolcall.py"),
    ("https://raw.githubusercontent.com/foqunty/turkce-ozet-halusinasyon-benchmark/main/benchmark/scripts/ortak.py", "bench/scripts/ortak.py"),
    ("https://raw.githubusercontent.com/foqunty/turkce-ozet-halusinasyon-benchmark/main/benchmark/scripts/puanla.py", "bench/scripts/puanla.py"),
]:
    urllib.request.urlretrieve(url, dst)
sys.path[:0] = [".", "bench/scripts"]
import eval_toolcall as ET
import puanla, ortak
""")

code("""
from huggingface_hub import hf_hub_download
def dl(repo, path):
    return hf_hub_download(repo, path, repo_type="dataset", token=HF_TOKEN)

test_convs = [json.loads(l) for l in open(dl("foqunty/fitkoc-tool-calling-tr", "test.jsonl"), encoding="utf-8") if l.strip()]
TOOLS = test_convs[0]["tools"]
TOOL_INDEX = {t["function"]["name"]: t["function"] for t in TOOLS}
turns = [t for c in test_convs for t in ET.build_turns(c)]
print(len(test_convs), "test conversations ->", len(turns), "assistant turns,",
      sum(bool(ET.gold_calls(g)) for _, g in turns), "need a tool")

questions = []
for f in ("data/sorular_insan.csv", "data/sorular_ai.csv"):
    questions += ortak.oku(dl("foqunty/turkce-ozet-halusinasyon", f))
print(len(questions), "Week 4 benchmark questions")
""")

code("""
from unsloth import FastLanguageModel
import torch, gc

def load(name):
    m, tok = FastLanguageModel.from_pretrained(name, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True, token=HF_TOKEN)
    FastLanguageModel.for_inference(m)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return m, tok

GPU = torch.cuda.get_device_name(0)
print(GPU)
""")

code("""
def clean_msgs(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out

@torch.no_grad()
def generate(model, tokenizer, chats, tools=None, max_new_tokens=400, batch_size=8):
    texts = [tokenizer.apply_chat_template(clean_msgs(c), tools=tools, add_generation_prompt=True, tokenize=False) for c in chats]
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\\r{min(i + batch_size, len(texts))}/{len(texts)}", end="")
    print()
    return outs

tool_chats = [ctx for ctx, _ in turns]
bench_chats = [[{"role": "user", "content": ortak.istem(q["soru"])}] for q in questions]
tool_out, bench_out = {}, {}

# The base model is loaded on its own. (Switching the LoRA off with disable_adapter() inside
# Unsloth gave corrupted outputs in v1, so it is not used.)
for key, name in (("ft", LORA_REPO), ("base", BASE_MODEL)):
    t0 = time.time()
    model, tokenizer = load(name)
    tool_out[key] = generate(model, tokenizer, tool_chats, tools=TOOLS, max_new_tokens=300, batch_size=8)
    bench_out[key] = generate(model, tokenizer, bench_chats, tools=None, max_new_tokens=400, batch_size=16)
    print(key, f"{(time.time() - t0) / 60:.1f} min")
    del model; gc.collect(); torch.cuda.empty_cache()
""")

md("## 1. Tool-call test")

code("""
tool_scores, tool_rows = {}, {}
for k in ("base", "ft"):
    res = [ET.score_turn(g, o, TOOL_INDEX) for (_, g), o in zip(turns, tool_out[k])]
    tool_scores[k] = ET.summarize(res)
    tool_rows[k] = res
print(json.dumps(tool_scores, ensure_ascii=False, indent=1))
""")

code("""
# a few examples to read: where base and fine-tuned disagree
shown = 0
for (ctx, g), b, f, rb, rf in zip(turns, tool_out["base"], tool_out["ft"], tool_rows["base"], tool_rows["ft"]):
    if (rb.get("arguman_dogru"), rb.get("gereksiz_cagri")) != (rf.get("arguman_dogru"), rf.get("gereksiz_cagri")) and shown < 6:
        shown += 1
        print("USER:", next(m["content"] for m in reversed(ctx) if m["role"] == "user")[:200])
        print("GOLD:", ET.gold_calls(g) or (g.get("content") or "")[:150])
        print("BASE:", b[:250].replace("\\n", " "))
        print("FT  :", f[:250].replace("\\n", " "))
        print("-" * 80)
""")

md("## 2. Week 4 benchmark (summary + hallucination)")

code("""
def format_error(ans):
    a = (ans or "").strip()
    if not a:
        return "bos_cevap"
    if "<tool_call>" in a or re.match(r"^\\s*\\{\\s*\\"name\\"", a):
        return "tool_call_cikti"
    if len([s for s in re.split(r"(?<=[.!?])\\s+", a) if s.strip()]) > 6:
        return "uzun_cevap"
    return None

bench_scores, bench_rows = {}, {}
for k in ("base", "ft"):
    outs = bench_out[k]
    rows = []
    for q, a in zip(questions, outs):
        r = puanla.puanla_satir(q, a)
        r.update(soru_id=q["id"], kaynak=q["kaynak"], zorluk=q["zorluk"], format_hatasi=format_error(a), cevap=a)
        rows.append(r)
    n = len(rows)
    fe = [r["format_hatasi"] for r in rows if r["format_hatasi"]]
    bench_scores[k] = {
        "n": n,
        "dogruluk_%": round(100 * sum(r["dogru_mu"] for r in rows) / n, 1),
        "olgu_ort": round(sum(r["olgu_bulunan"] for r in rows) / n, 2),
        "uydurma_sayi_%": round(100 * sum(bool(r["halu_sayi"]) for r in rows) / n, 1),
        "uydurma_isim_%": round(100 * sum(bool(r["halu_ad"]) for r in rows) / n, 1),
        "format_hatasi": len(fe),
        "format_hatasi_turleri": {x: fe.count(x) for x in sorted(set(fe))},
        "dogruluk_format_haric_%": round(100 * sum(r["dogru_mu"] for r in rows if not r["format_hatasi"]) / max(1, n - len(fe)), 1),
    }
    bench_rows[k] = rows
print(json.dumps(bench_scores, ensure_ascii=False, indent=1))
""")

md("## 3. Summary table and upload")

code("""
summary = {"model": MODEL, "base_model": BASE_MODEL, "lora": LORA_REPO, "gpu": GPU,
           "decoding": "greedy", "tool_call": tool_scores, "week4_benchmark": bench_scores}
lines = ["| model | bench % | format error (bench) | tool right % | arguments % | unnecessary calls | missed calls | format error (tool) |",
         "|---|---|---|---|---|---|---|---|"]
for k, label in (("base", f"{MODEL} (base)"), ("ft", f"{MODEL} + LoRA")):
    b, t = bench_scores[k], tool_scores[k]
    lines.append(f"| {label} | {b['dogruluk_%']} | {b['format_hatasi']} | {t['tool_dogru_%']} | {t['arguman_%']} | {t['gereksiz_cagri']} | {t['kacan_cagri']} | {t['format_hatasi']} |")
table = "\\n".join(lines)
print(table)

os.makedirs("eval", exist_ok=True)
json.dump(summary, open("eval/summary.json", "w"), ensure_ascii=False, indent=1)
open("eval/table.md", "w").write(table + "\\n")
# per-turn tool results (tool names only, no conversation text)
json.dump(tool_rows, open("eval/toolcall_turns.json", "w"), ensure_ascii=False)

from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
api.upload_folder(folder_path="eval", path_in_repo="eval", repo_id=LORA_REPO, commit_message="Add base vs fine-tuned evaluation")
print("https://huggingface.co/" + LORA_REPO + "/tree/main/eval")
""")

code("""
# Full answers (contain text from the gated benchmark) go to a PRIVATE dataset repo only.
import csv
priv = f"{HF_USER}/fitkoc-eval-outputs"
api.create_repo(priv, repo_type="dataset", private=True, exist_ok=True)
for k in ("base", "ft"):
    with open(f"bench_{MODEL}_{k}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bench_rows[k][0].keys()))
        w.writeheader(); w.writerows(bench_rows[k])
    with open(f"tool_{MODEL}_{k}.jsonl", "w", encoding="utf-8") as f:
        for (ctx, g), o in zip(turns, tool_out[k]):
            f.write(json.dumps({"gold": g, "output": o}, ensure_ascii=False) + "\\n")
    for fn in (f"bench_{MODEL}_{k}.csv", f"tool_{MODEL}_{k}.jsonl"):
        api.upload_file(path_or_fileobj=fn, path_in_repo=f"{MODEL}/{fn}", repo_id=priv, repo_type="dataset")
print("private:", "https://huggingface.co/datasets/" + priv)
""")

nb = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
for c in nb["cells"]:
    src = c["source"].split("\n")
    c["source"] = [l + "\n" for l in src[:-1]] + [src[-1]]
out = Path(__file__).with_name("fitkoc_eval.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)

# Same code as a script, to run inside the training session right after training
# (Colab often has no free GPU for a second session):
#   exec(open("eval_colab.py").read())
script = ["# Generated by notebooks/make_eval_notebook.py — base vs fine-tuned evaluation.",
          "# Run inside the training notebook after training:  exec(open('eval_colab.py').read())",
          "import gc, torch",
          "for _v in ('trainer', 'model'):",
          "    globals().pop(_v, None)",
          "gc.collect(); torch.cuda.empty_cache()"]
for c in nb["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] != "code" or src.startswith("%%capture"):
        continue
    script.append("\n# ----\n" + src)
Path(__file__).resolve().parent.parent.joinpath("scripts", "eval_colab.py").write_text("\n".join(script) + "\n", encoding="utf-8")
