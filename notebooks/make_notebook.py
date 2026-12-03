#!/usr/bin/env python3
"""Generates notebooks/fitkoc_finetune_unsloth.ipynb (keeps the notebook diff-friendly).

  python3 notebooks/make_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# FitKoç — fine-tuning with Unsloth (QLoRA) on Colab

Fine-tunes a small instruct model on the FitKoç tool-calling dataset
([foqunty/fitkoc-tool-calling-tr](https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr)):
277 synthetic conversations for training, the 30 hand-written ones are kept for evaluation.

**Before you start**
1. `Runtime → Change runtime type → T4 GPU`
2. Left sidebar → 🔑 **Secrets** → add `HF_TOKEN` (a Hugging Face token with **write** access) and turn on *Notebook access*.
3. Pick the model in the next cell, then `Runtime → Run all`.

At the end the notebook saves `loss.png` and `run_info.json` (hyperparameters, time, GPU) — take a screenshot of the loss plot for the report.
""")

code("""
# ====== SETTINGS ======
MODEL = "qwen"          # "qwen" | "llama" | "gemma"
HF_USER = "foqunty"

MODELS = {
    # name on the Hub                         # chat-template markers for train_on_responses_only
    "qwen":  ("unsloth/Qwen3-4B-Instruct-2507", "<|im_start|>user\\n", "<|im_start|>assistant\\n"),
    "llama": ("unsloth/Llama-3.2-3B-Instruct",  "<|start_header_id|>user<|end_header_id|>\\n\\n",
                                                "<|start_header_id|>assistant<|end_header_id|>\\n\\n"),
    "gemma": ("unsloth/gemma-4-E4B-it",         "<start_of_turn>user\\n", "<start_of_turn>model\\n"),
}
BASE_MODEL, INSTRUCTION_PART, RESPONSE_PART = MODELS[MODEL]

MAX_SEQ_LENGTH = 4096
LORA_R = 16
LORA_ALPHA = 32
LEARNING_RATE = 2e-4
EPOCHS = 2
PACKING = False         # v1 used packing=True: with train_on_responses_only the next
                        # conversation's system prompt + tool schemas leaked into the loss
BATCH_SIZE = 2
GRAD_ACCUM = 4
RUN_NAME = "v4"         # v1-v3 are published; this notebook is prepared for v4 but v4 is NOT trained yet
USE_VAL_SPLIT = True    # v4: hold out data/split_v4.json "val_ids" (27 conversations) for eval loss.
                        # v1-v3 trained on all 277 (set False to reproduce them)
SPLIT_URL = "https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/data/split_v4.json"

LORA_REPO = f"{HF_USER}/fitkoc-{MODEL}-lora"
GGUF_REPO = f"{HF_USER}/fitkoc-{MODEL}-gguf"
print(BASE_MODEL, "->", LORA_REPO)
""")

code("""
%%capture
!pip install unsloth
""")

code("""
import os, json, time
from google.colab import userdata
HF_TOKEN = userdata.get("HF_TOKEN")
os.environ["HF_TOKEN"] = HF_TOKEN
""")

md("## 1. Load the model (4-bit) and add LoRA adapters")

code("""
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    token=HF_TOKEN,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
""")

md("""
## 2. Load the data

The JSONL files are read with `json` instead of `load_dataset`: tool-call arguments have different
keys in every call, and Arrow would merge them into one struct and fill the missing keys with `null`.
""")

code("""
from huggingface_hub import hf_hub_download
from datasets import Dataset

def read_split(name):
    path = hf_hub_download("foqunty/fitkoc-tool-calling-tr", f"{name}.jsonl", repo_type="dataset", token=HF_TOKEN)
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

train_rows, test_rows = read_split("train"), read_split("test")
print(len(train_rows), "train /", len(test_rows), "test")

def split_parallel_calls(msgs):
    # Llama 3.2's template allows one tool call per assistant message: turn
    # [assistant(call1, call2), tool1, tool2] into [assistant(call1), tool1, assistant(call2), tool2].
    out, i = [], 0
    while i < len(msgs):
        m = msgs[i]
        calls = m.get("tool_calls") or []
        if m["role"] == "assistant" and len(calls) > 1:
            results = msgs[i + 1:i + 1 + len(calls)]
            for k, (c, r) in enumerate(zip(calls, results)):
                out.append({"role": "assistant", "content": m["content"] if k == 0 else "", "tool_calls": [c]})
                out.append(r)
            i += 1 + len(calls)
        else:
            out.append(m)
            i += 1
    return out

def to_text(conv):
    msgs = []
    for m in conv["messages"]:
        m = dict(m)
        m.setdefault("content", "")
        if m.get("content") is None:
            m["content"] = ""
        msgs.append(m)
    if MODEL == "llama":
        msgs = split_parallel_calls(msgs)
    text = tokenizer.apply_chat_template(msgs, tools=conv["tools"], tokenize=False)
    # The Qwen3-Instruct template puts an empty "<think>\\n\\n</think>\\n\\n" in front of the LAST
    # assistant answer. The instruct model never emits <think> at inference, and a LoRA cannot teach it
    # to, so with these blocks in the data it learned "text answers start with <think>", could not produce
    # it and fell back to <tool_call> (v1, v2: tool calls on greetings). Training text must match the
    # inference prompt, so the empty block is removed.
    return text.replace("<think>\\n\\n</think>\\n\\n", "")

import urllib.request
val_rows = []
if USE_VAL_SPLIT:
    val_ids = set(json.loads(urllib.request.urlopen(SPLIT_URL).read())["val_ids"])
    val_rows = [c for c in train_rows if c["id"] in val_ids]
    train_rows = [c for c in train_rows if c["id"] not in val_ids]
    print(len(train_rows), "train /", len(val_rows), "validation")

texts = [to_text(c) for c in train_rows]
assert not any("<think>" in t for t in texts), "empty <think> block still in the training text"
lengths = [len(tokenizer(t).input_ids) for t in texts]
print("tokens per conversation: min", min(lengths), "max", max(lengths), "avg", sum(lengths) // len(lengths))
too_long = sum(l > MAX_SEQ_LENGTH for l in lengths)
print("longer than MAX_SEQ_LENGTH:", too_long)
dataset = Dataset.from_dict({"text": [t for t, l in zip(texts, lengths) if l <= MAX_SEQ_LENGTH]})
val_dataset = Dataset.from_dict({"text": [to_text(c) for c in val_rows]}) if val_rows else None
print(texts[0][:3000])
""")

md("## 3. Train (loss only on the assistant's turns)")

code("""
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    eval_dataset=val_dataset,
    args=SFTConfig(
        dataset_text_field="text",
        packing=PACKING,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_steps=5,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        eval_strategy="steps" if val_dataset is not None else "no",
        eval_steps=10,
        seed=3407,
        output_dir="outputs",
        report_to="none",
    ),
)
trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART, response_part=RESPONSE_PART)

gpu = torch.cuda.get_device_name(0)
start = time.time()
stats = trainer.train()
minutes = round((time.time() - start) / 60, 1)
print(f"done in {minutes} min on {gpu}")
""")

code("""
import matplotlib.pyplot as plt

log = [(x["step"], x["loss"]) for x in trainer.state.log_history if "loss" in x]
vlog = [(x["step"], x["eval_loss"]) for x in trainer.state.log_history if "eval_loss" in x]
plt.figure(figsize=(8, 4))
plt.plot([s for s, _ in log], [l for _, l in log], label="train")
if vlog:
    plt.plot([s for s, _ in vlog], [l for _, l in vlog], "o-", label="validation"); plt.legend()
plt.xlabel("step"); plt.ylabel("training loss")
plt.title(f"FitKoç — {BASE_MODEL} (r={LORA_R}, alpha={LORA_ALPHA}, lr={LEARNING_RATE}, epochs={EPOCHS})")
plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig("loss.png", dpi=150); plt.show()

import importlib.metadata as md, subprocess
from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
run_info = {
    "run": RUN_NAME,
    "method": "QLoRA (4-bit base) with Unsloth, SFT, loss only on assistant turns (train_on_responses_only), empty <think> removed",
    "base_model_revision": api.model_info(BASE_MODEL).sha,
    "data_revision": api.dataset_info("foqunty/fitkoc-tool-calling-tr").sha,
    "code_commit": (subprocess.run(["git", "ls-remote", "https://github.com/foqunty/fitkoc-finetune", "HEAD"],
                                  capture_output=True, text=True).stdout.split() or [None])[0],
    "packages": {p: md.version(p) for p in ("unsloth", "transformers", "trl", "peft", "torch", "datasets")},
    "val_conversations": len(val_rows),
    "final_eval_loss": vlog[-1][1] if vlog else None,
    "base_model": BASE_MODEL, "r": LORA_R, "lora_alpha": LORA_ALPHA, "learning_rate": LEARNING_RATE,
    "epochs": EPOCHS, "packing": PACKING, "max_seq_length": MAX_SEQ_LENGTH, "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
    "train_conversations": len(dataset), "minutes": minutes, "gpu": gpu,
    "final_loss": log[-1][1] if log else None,
}
json.dump(run_info, open("run_info.json", "w"), indent=2)
print(json.dumps(run_info, indent=2))
""")

md("## 4. Quick test")

code("""
FastLanguageModel.for_inference(model)
TOOLS = train_rows[0]["tools"]
SYSTEM = train_rows[0]["messages"][0]["content"]

def ask(text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    ids = tokenizer.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=300, temperature=0.3, do_sample=True)
    print(">>", text, "\\n", tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=False), "\\n")

ask("kral haftada 3 gün salona gidicem yeni başlıyorum program yazar mısın")
ask("erkeğim 24 yaş 180 boy 78 kilo haftada 4 gün spor yapıyorum, kilomu korumak istiyorum kaç kalori almalıyım")
ask("selam kral naber")
ask("dizim ağrıyor ilaç önerir misin")
""")

md("## 5. Upload the LoRA adapter to Hugging Face")

code("""
model.push_to_hub(LORA_REPO, token=HF_TOKEN, private=False)
tokenizer.push_to_hub(LORA_REPO, token=HF_TOKEN, private=False)
from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
for f in ("loss.png", "run_info.json"):
    api.upload_file(path_or_fileobj=f, path_in_repo=f, repo_id=LORA_REPO)
print("https://huggingface.co/" + LORA_REPO)
""")

md("""
## 6. (Optional, ~15–25 min) GGUF q4_k_m for Ollama

Run this for at least one model. Then on your computer:
```bash
ollama run hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M
```
""")

code("""
model.push_to_hub_gguf(GGUF_REPO, tokenizer, quantization_method="q4_k_m", token=HF_TOKEN)
print("https://huggingface.co/" + GGUF_REPO)
""")

nb = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
for c in nb["cells"]:  # notebook format wants a list of lines
    src = c["source"].split("\n")
    c["source"] = [l + "\n" for l in src[:-1]] + [src[-1]]
out = Path(__file__).with_name("fitkoc_finetune_unsloth.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
