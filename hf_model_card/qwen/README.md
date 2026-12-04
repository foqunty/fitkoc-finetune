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

# FitCoach

<h3 align="center">A Turkish gym and nutrition coach that calls real tools — Qwen3-4B fine-tuned with LoRA</h3>

<p align="center">
  <a href="https://colab.research.google.com/github/foqunty/fitkoc-finetune/blob/main/notebooks/fitkoc_finetune_unsloth.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf"><img alt="Model" src="https://img.shields.io/badge/Model-fitkoc--qwen--v4-yellow?logo=huggingface"></a>
  <a href="https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-fitkoc--tool--calling--tr-yellow?logo=huggingface"></a>
  <a href="https://github.com/foqunty/fitkoc-app"><img alt="App" src="https://img.shields.io/badge/app-fitkoc--app-blue"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b><a href="https://mother-gnome-joke-clarke.trycloudflare.com">Live demo</a></b> · <a href="https://foqunty.github.io/#/fine-tune">Portfolio page</a> · <a href="docs/evaluation_details.md">Evaluation details</a></p>

## Overview

FitCoach plans workouts and meals in casual Turkish. It decides when to call one of four tools, gets the real result and answers with it. Trained by **Sedat Çoban** with Unsloth on a free Colab T4.

**v4 is the current model** (the one the app runs). Against base Qwen3-4B it raises end-to-end "request met" from **2/11 to 7/11** and picks the right tool in **8/8** scenarios with complete information (base 3/8). The cost: **26/79** unnecessary calls on text turns (base 5/79).

![FitCoach app: a call with an invented day count is blocked, the model asks, then the real workout tool runs](https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/results/screenshots/demo.gif)

## Highlights

- **Real tool results.** Every tool result in the training data comes from the same code as the app: 217/217 calls reproduce.
- **Measured both ways.** Gain and cost on a hand-written test set and 25 balanced scenarios, with a scorer fixed after four outside reviews.
- **Runs locally.** GGUF q4_k_m in Ollama, 3–10 s per answer on a laptop.

## Quick start

```bash
ollama create fitkoc -f Modelfile                 # v4 GGUF + FitCoach system prompt
ollama run fitkoc --think=false "selam kral naber"
python3 scripts/demo_toolcall.py "Erkeğim, 25 yaşındayım, boyum 180 cm, kilom 80. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Günlük kalorimi hesaplar mısın?"
```

![FitCoach in Ollama: the model calls kalori_hesapla, the real tool runs, the answer repeats its numbers](https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/results/screenshots/ollama_fitkoc_tool.png)

| Tool | Does |
|---|---|
| `egzersiz_ara` | exercises by muscle group, equipment, level |
| `antrenman_programi_olustur` | weekly program, 1–7 days, gym or home |
| `kalori_hesapla` | daily calories and macros (Mifflin–St Jeor) |
| `beslenme_plani_olustur` | meal plan, 2–6 meals, vegan / vegetarian, allergies |

## Results

Ollama, GGUF q4_k_m, temperature 0, same prompt format for base and fine-tuned.

**Hand-written test set** (30 conversations, 100 turns, never trained on)

| Model | Right tool | Args (strict / lenient) | Missed calls | Unnecessary calls | Format errors |
|---|---|---|---|---|---|
| Qwen3-4B base | 71.4% | 0% / 42.9% | 6/21 | **5/79** | **0** |
| **FitCoach v4** | **71.4%** | **33.3% / 47.6%** | **3/21** | 26/79 | 1 |
| FitCoach v3 | 57.1% | 28.6% / 42.9% | 4/21 | 32/79 | 2 |
| Llama-3.2-3B base | 4.8% | 0% / 4.8% | 8/21 | 37/79 | 38 |
| Llama-3.2-3B + LoRA | 52.4% | 9.5% / 38.1% | 3/21 | 28/79 | 11 |

**25 balanced scenarios** (end-to-end: the model's own call runs on the real tool)

| Model | Right tool (11 calls) | Unnecessary calls (14) | Asks for missing info (8) | Request met (11) |
|---|---|---|---|---|
| Qwen3-4B base | 27.3% | **0/14** | **8/8** | 2/11 |
| **FitCoach v4** | 81.8% | 2/14 | 6/8 | **7/11** |
| FitCoach v3 | **90.9%** | 2/14 | 6/8 | 6/11 |
| Llama-3.2-3B base | 36.4% | 11/14 | 0/8 | 1/11 |
| Llama-3.2-3B + LoRA | 81.8% | 5/14 | 3/8 | 4/11 |

**Week 4 benchmark** (Turkish summaries, 150 questions)

| Model | Accuracy | Made-up numbers |
|---|---|---|
| Qwen3-4B base | 2.0% | 43% |
| **FitCoach v4** | 4.7% | **1.3%** |
| FitCoach v3 | **15.3%** | 3.3% |
| Llama-3.2-3B base → + LoRA | 58.7% → 51.3% | 0% → 0% |

**Why.** Fine-tuning taught the model to call tools and copy their numbers, so made-up numbers in summaries fall from 43% to 1–3%. It also learned to call too early: only 45 of 510 coach turns in the data were questions. v4 adds 84 ask-first conversations and cuts unnecessary calls 32 → 26, still above base. On Week 4, v4 scores lower than v3 (4.7% vs 15.3%; v4 runs with the app prompt it was trained on) and Llama lost 7.4 points: the usual cost of a narrow fine-tune. Full tables: [`docs/evaluation_details.md`](https://github.com/foqunty/fitkoc-finetune/blob/main/docs/evaluation_details.md).

## Data

| Set | Source | Conversations | With tool calls |
|---|---|---|---|
| test | written by hand | 30 | 57% |
| train (v1–v3, Llama) | Claude Opus 5.5 ([prompt](https://github.com/foqunty/fitkoc-finetune/blob/main/data/sentetik_src/PROMPT.md)), tool results from real code | 277 | 60% |
| train (v4) | the 277 + 84 ask-first ([`build_v4.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/build_v4.py)) | 361 | |

Checked by a validator (schema, arguments, duplicates, Turkish characters) and 50 conversations read by hand: 28 ok, 22 fixed, 0 deleted ([report](https://github.com/foqunty/fitkoc-finetune/blob/main/data/inceleme/RAPOR.md)).

## Training

QLoRA, r=16, alpha=32, lr=2e-4, max_seq_length 4096, batch 2 × 4, loss on assistant turns only.

| | Epochs | Data | Time (T4) | Final loss | Weights |
|---|---|---|---|---|---|
| **Qwen v4** | 2 | 361 | 28 min | 0.39 | [LoRA](https://huggingface.co/foqunty/fitkoc-qwen-v4-lora) · [GGUF](https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf) |
| Qwen v3 | 2 | 277 | 22 min | 0.46 | [LoRA](https://huggingface.co/foqunty/fitkoc-qwen-lora) · [GGUF](https://huggingface.co/foqunty/fitkoc-qwen-gguf) |
| Llama 3.2 3B | 2 | 277 | 17 min | 0.63 | [LoRA](https://huggingface.co/foqunty/fitkoc-llama-lora) · [GGUF](https://huggingface.co/foqunty/fitkoc-llama-gguf) |

| **Qwen v4** | Qwen v3 | Llama |
|---|---|---|
| ![Qwen v4 loss](https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/results/qwen_v4/loss.png) | ![Qwen v3 loss](https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/results/qwen_v3/loss.png) | ![Llama loss](https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/results/llama/loss.png) |

v1 and v2 called tools on everything: the Qwen3 template adds an empty `<think>` block before text answers, so the model learned to skip text. v3 removes it ([details](https://github.com/foqunty/fitkoc-finetune/blob/main/docs/evaluation_details.md#what-went-wrong-in-v1-and-v2)).

## Reproduce

```bash
python3 scripts/build_v4.py                                   # build the v4 training set
python3 scripts/eval_ollama.py --name v4 --model hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M --tool-only --system-file data/templates/system_prompt_app.txt
python3 scripts/eval_scenarios.py --name v4 --model hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M
python3 -m unittest discover -s tests
```

## Limitations

- v4 still calls too early when information is missing. The app blocks calls with invented required values, but that only cuts unnecessary calls 26 → 23/79 (base 5 → 3) and blocks 0/18 needed calls: most early calls skip a question about days or experience, which the app leaves to defaults ([`eval_app_checks.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_app_checks.py)).
- Small, unbalanced test set; the scenarios are AI-written.
- Not medical advice: injuries and medication go to a doctor.

## License

MIT. Base model: [Qwen license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

---

<p align="center">
  <a href="https://www.linkedin.com/in/sedat-%C3%A7oban-508b74386"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-Sedat%20%C3%87oban-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"></a>
  <a href="mailto:sedatcoban655@gmail.com"><img alt="Email" src="https://img.shields.io/badge/Email-sedatcoban655%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white"></a>
  <a href="https://huggingface.co/foqunty"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-foqunty-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white"></a>
</p>
