---
base_model: foqunty/fitkoc-qwen-lora
license: apache-2.0
language:
- tr
tags:
- gguf
- ollama
- tool-calling
- turkish
---

# FitKoç — Qwen3-4B GGUF (q4_k_m)

The [FitKoç LoRA](https://huggingface.co/foqunty/fitkoc-qwen-lora) merged into Qwen3-4B-Instruct-2507 and quantized to GGUF q4_k_m (2.5 GB) for Ollama and llama.cpp. A casual Turkish gym and nutrition coach that calls four tools.

```bash
ollama run hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M
```

Trained by **Sedat Çoban** (NEXA Fellowship). The repo includes a `system` file, so `ollama run` above already uses the FitKoç system prompt (Turkish, casual, and it says who trained it). The model was trained with that system prompt and four tool schemas; for tool calling, use the [Modelfile](https://github.com/foqunty/fitkoc-finetune/blob/main/Modelfile) (adds the system prompt) or the [app](https://github.com/foqunty/fitkoc-app), which also runs the tools.

Training details, evaluation and known issues: [model card](https://huggingface.co/foqunty/fitkoc-qwen-lora) · [code](https://github.com/foqunty/fitkoc-finetune)
