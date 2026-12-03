---
base_model: foqunty/fitkoc-qwen-v4-lora
license: apache-2.0
language:
- tr
tags:
- gguf
- ollama
- tool-calling
- turkish
---

# FitCoach v4 — Qwen3-4B GGUF (q4_k_m)

The [FitCoach v4 LoRA](https://huggingface.co/foqunty/fitkoc-qwen-v4-lora) merged into Qwen3-4B-Instruct-2507 and quantized to GGUF q4_k_m (2.5 GB) for Ollama and llama.cpp. A casual Turkish gym and nutrition coach that calls four tools. The [FitCoach app](https://github.com/foqunty/fitkoc-app) runs this model.

```bash
ollama run hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M
```

Trained by **Sedat Çoban**. The repo includes a `system` file, so `ollama run` above uses the FitCoach system prompt that v4 was trained with. For tool calling, use the [Modelfile](https://github.com/foqunty/fitkoc-finetune/blob/main/Modelfile) or the [app](https://github.com/foqunty/fitkoc-app), which also runs the tools.

Against v3 on the hand-written test set: unnecessary calls 32/79 → 26/79 (base Qwen 5/79), right tool 57.1% → 71.4%; in the balanced scenarios 8/8 on complete info kept and "request met" 6/11 → 7/11. Training details, evaluation and known issues: [v4 model card](https://huggingface.co/foqunty/fitkoc-qwen-v4-lora) · [code](https://github.com/foqunty/fitkoc-finetune). v3: [foqunty/fitkoc-qwen-gguf](https://huggingface.co/foqunty/fitkoc-qwen-gguf).
