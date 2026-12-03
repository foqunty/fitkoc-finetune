---
base_model: unsloth/Qwen3-4B-Instruct-2507
library_name: peft
license: apache-2.0
language:
- tr
tags:
- lora
- unsloth
- tool-calling
- function-calling
- turkish
- fitness
datasets:
- foqunty/fitkoc-tool-calling-tr
pipeline_tag: text-generation
---

# FitCoach — Qwen3-4B-Instruct LoRA (Turkish gym coach with tool calling)

A LoRA adapter that turns Qwen3-4B-Instruct-2507 into **FitCoach**, a casual Turkish gym and nutrition coach that calls four tools instead of guessing.

[Code & evaluation](https://github.com/foqunty/fitkoc-finetune) · [Dataset](https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr) · [GGUF for Ollama](https://huggingface.co/foqunty/fitkoc-qwen-gguf) · [App](https://github.com/foqunty/fitkoc-app)

## Use

```bash
ollama run hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M
```

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained("foqunty/fitkoc-qwen-lora", load_in_4bit=True)
```

The model was trained with one fixed Turkish system prompt and four tool schemas (`egzersiz_ara`, `antrenman_programi_olustur`, `kalori_hesapla`, `beslenme_plani_olustur`); both are in the dataset rows (`messages[0]`, `tools`). Use the standard Qwen3 chat format with `tools=`; the model answers with `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` or with plain text.

## Data

- train: 277 synthetic conversations (Claude Opus 5.5 wrote the dialogue and tool calls; every tool result was computed by the real tool code), 50 reviewed by hand
- test: 30 hand-written conversations, not used for training

## Training

| | |
|---|---|
| Method | QLoRA (4-bit), Unsloth, loss on assistant turns only |
| LoRA | r = 16, alpha = 32, dropout 0, all attention + MLP projections |
| Optimizer | AdamW 8-bit, lr 2e-4, linear schedule, 5 warmup steps |
| Epochs / batch | 2 epochs, batch 2 × grad accumulation 4, no packing |
| max_seq_length | 4096 |
| Hardware / time | Tesla T4 (Colab), 22 minutes, final training loss 0.46 |

The empty `<think>…</think>` block that the Qwen3 template adds before the last answer was removed from the training text, so training matches the inference prompt. Earlier runs with that block (and with packing) learned to call tools on almost every message.

## Evaluation

Base vs fine-tuned, both as GGUF q4_k_m in Ollama, temperature 0, prompts in the training chat format. Tool-call test: every assistant turn of the 30 hand-written test conversations (21 turns need a tool, 79 need text). Week 4 benchmark: [Turkish summary + hallucination benchmark](https://github.com/foqunty/turkce-ozet-halusinasyon-benchmark), 150 questions.

| | Right tool | Right arguments | Unnecessary calls | Missed calls | Format errors | Week 4 bench | Made-up numbers |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 71.4% | 0% | 4 / 79 | 6 / 21 | 0 | 2.0% | 43% |
| **+ this LoRA** | 57.1% | **28.6%** | 32 / 79 | 4 / 21 | 2 | **15.3%** | **3%** |

The base model picks plausible tools but never fills the arguments exactly; the fine-tuned model gets 28.6% of calls exactly right. It also calls tools more eagerly than the hand-written coach, who asks one question at a time (32 of 79 text turns), and sometimes invents a missing value instead of asking. On the summary benchmark it stops changing numbers (43% → 3% of summaries with a made-up number).

## Known issues

- Calls tools too eagerly: when only part of the information is given it sometimes fills the rest with guesses (e.g. age and height for a calorie calculation) instead of asking.
- Trained on a small synthetic set; unusual phrasing can still lead to a wrong tool or argument.
- Tool results depend on the small local databases in the repo.
- Not medical advice: injury, medication and illness questions are referred to a doctor.
