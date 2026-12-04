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

# FitCoach v4

<p align="center">
  <a href="https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf"><img alt="GGUF" src="https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-q4__k__m-yellow"></a>
  <a href="https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-fitkoc--tool--calling--tr-yellow"></a>
  <a href="https://github.com/foqunty/fitkoc-finetune"><img alt="Code" src="https://img.shields.io/badge/GitHub-fitkoc--finetune-black"></a>
  <a href="https://github.com/foqunty/fitkoc-app"><img alt="App" src="https://img.shields.io/badge/app-fitkoc--app-blue"></a>
</p>

LoRA adapter that turns Qwen3-4B-Instruct-2507 into a casual Turkish gym and nutrition coach that calls four tools. Trained by **Sedat Çoban**. The [FitCoach app](https://github.com/foqunty/fitkoc-app) runs this model.

| | |
|---|---|
| Base model | Qwen3-4B-Instruct-2507 |
| Method | QLoRA (Unsloth), r=16, alpha=32, lr=2e-4, 2 epochs, max_seq_length 4096 |
| Data | 361 Turkish conversations (277 synthetic + 84 ask-first), tool results from real code |
| Training | 27.8 min on a free Colab T4, final loss 0.39 (`loss.png`, `run_info.json` in this repo) |
| Tools | `egzersiz_ara`, `antrenman_programi_olustur`, `kalori_hesapla`, `beslenme_plani_olustur` |

## Quick start

```bash
ollama run hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M
```

For tool calling, use the [app](https://github.com/foqunty/fitkoc-app) or the [Modelfile](https://github.com/foqunty/fitkoc-finetune/blob/main/Modelfile) with the tool schemas in [`data/tools.json`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/tools.json).

## Results

Ollama, GGUF q4_k_m, temperature 0.

| | Base Qwen3-4B | **FitCoach v4** | FitCoach v3 |
|---|---|---|---|
| Right tool (hand-written test) | 71.4% | **71.4%** | 57.1% |
| Right args, strict / lenient | 0% / 42.9% | **33.3% / 47.6%** | 28.6% / 42.9% |
| Unnecessary calls (79 text turns) | **5** | 26 | 32 |
| Right tool, complete info (scenarios) | 3/8 | **8/8** | **8/8** |
| Request met end-to-end (scenarios) | 2/11 | **7/11** | 6/11 |
| Week 4 benchmark / made-up numbers | 2.0% / 43% | 4.7% / **1.3%** | **15.3%** / 3.3% |

Full evaluation: [GitHub](https://github.com/foqunty/fitkoc-finetune#results).

## Limitations

- Still calls a tool before asking when information is missing and may invent a value (e.g. "program lazım" → `gun_sayisi: 4`); the app blocks such calls.
- With only the required field given, it sometimes asks for optional info instead of calling.
- Lower than v3 on the Week 4 summary benchmark.
- Not medical advice: injury, medication and illness questions go to a doctor.
