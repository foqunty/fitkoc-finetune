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

# FitCoach v4 — a Turkish gym coach that calls tools (LoRA)

Trained by **Sedat Çoban**. LoRA adapter for Qwen3-4B-Instruct-2507, the fourth training run of [FitCoach](https://github.com/foqunty/fitkoc-finetune). It plans workouts and meals in casual Turkish by calling four tools (`egzersiz_ara`, `antrenman_programi_olustur`, `kalori_hesapla`, `beslenme_plani_olustur`). The [FitCoach app](https://github.com/foqunty/fitkoc-app) runs this version.

- GGUF q4_k_m for Ollama: [foqunty/fitkoc-qwen-v4-gguf](https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf)
- Previous version (v3): [foqunty/fitkoc-qwen-lora](https://huggingface.co/foqunty/fitkoc-qwen-lora), which has the full model card

## What changed from v3

v3 called tools too early when information was missing (32 unnecessary calls on the 79 text turns of the hand-written test set; base Qwen 5) and filled the gap with invented values. The cause was in the training data: only 45 of 510 coach turns were questions. v4 trains on [`data/sentetik_v4.jsonl`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/sentetik_v4.jsonl) (361 conversations, built by [`scripts/build_v4.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/build_v4.py)):

- 14 conversations that sent the calorie target to the meal plan in the same turn as the calorie calculation now go calculate → result → plan.
- 84 new AI-written conversations: ask first when information is missing, then call; text-only answers to questions that need no tool; unknown allergens answered with the tool's warning and no menu.
- When the stored meal plan is more than 10 % off the target, the answer says so.
- The app's system prompt ("FitCoach").

## Training

QLoRA with Unsloth on a free Colab T4, 27.8 minutes. r=16, lora_alpha=32, lr=2e-4, 2 epochs, batch 2 × grad accum 4, max_seq_length 4096, loss only on assistant turns, empty `<think>` block removed from the training text. 334 training / 27 validation conversations. Final training loss 0.39, validation loss 1.19 → 0.92. Notebook: [`notebooks/fitkoc_finetune_unsloth.ipynb`](https://github.com/foqunty/fitkoc-finetune/blob/main/notebooks/fitkoc_finetune_unsloth.ipynb) (`RUN_NAME = "v4"`). `loss.png` and `run_info.json` are in this repo.

## Results (Ollama, GGUF q4_k_m, temperature 0, scorer v2.3)

Hand-written test set (30 conversations, 100 turns, 21 need a tool; never trained on), tool results recomputed with the current tool code:

| Model | Right tool | Right args (strict / lenient) | Missed calls | Unnecessary calls | Follow-up question | Calls with invented values |
|---|---|---|---|---|---|---|
| Qwen3-4B base | 71.4% | 0% / 42.9% | 6 / 21 | **5 / 79** | **88.6%** | 16 / 20 |
| v3 | 57.1% | 28.6% / 42.9% | 4 / 21 | 32 / 79 | 25.0% | 19 / 49 |
| **v4** | **71.4%** | **33.3% / 47.6%** | **3 / 21** | 26 / 79 | 34.1% | 16 / 44 |

25 balanced scenarios (AI-written, evaluation only), end-to-end with the model's own call:

| Model | Right tool on complete info | Asks for the missing info | Tool ran + text answer | Request met |
|---|---|---|---|---|
| Qwen3-4B base | 3 / 8 | **8 / 8** | 3 / 11 | 2 / 11 |
| v3 | **8 / 8** | 6 / 8 | **10 / 11** | 6 / 11 |
| **v4** | **8 / 8** | 6 / 8 | 9 / 11 | **7 / 11** |

**Honest reading:** a step in the right direction, not a fix. v4 keeps the calls on complete information and makes fewer unnecessary calls than v3, but still about five times as many as base Qwen. It still sometimes calls before asking and invents a value (live: "program lazım" → `gun_sayisi: 4`). With only the required field given, it now often asks for optional info instead of calling (1/3, v3 2/3), likely because several new training conversations ask for optional fields. The two calorie-gap scenarios still do not mention the gap. The 79 text answers are not judged by a person yet.

The app stops made-up values around the model: a call with a required value the user never gave is not run and the model is told to ask; allergies the user wrote are added to the meal-plan call; numbers in the answer that no message contains are shown as a warning. That is app code, not something the model learned.

## Use

```bash
ollama run hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M
```

For tool calling, use the [app](https://github.com/foqunty/fitkoc-app) (runs the tools) or render the Qwen chat prompt with the four tool schemas from [`data/tools.json`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/tools.json) and the system prompt from [`data/templates/system_prompt_app.txt`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/templates/system_prompt_app.txt).

Not medical advice: the model is trained to send injury, medication and illness questions to a doctor.
