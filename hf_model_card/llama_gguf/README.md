---
base_model: foqunty/fitkoc-llama-lora
license: llama3.2
language:
- tr
tags:
- gguf
- ollama
- tool-calling
- turkish
---

# FitCoach — Llama-3.2-3B GGUF (q4_k_m)

The [FitCoach LoRA](https://huggingface.co/foqunty/fitkoc-llama-lora) merged into Llama-3.2-3B-Instruct and quantized to GGUF q4_k_m (2.0 GB) for Ollama and llama.cpp. A casual Turkish gym and nutrition coach that calls four tools.

```bash
ollama run hf.co/foqunty/fitkoc-llama-gguf:Q4_K_M
```

The model was trained with a fixed Turkish system prompt and four tool schemas. The Ollama template attached to this GGUF differs from the Llama 3.2 template used in training; for tool calling, render prompts with the training template (`chat_template.jinja` in the LoRA repo) and use Ollama's raw mode, as in [`scripts/eval_ollama.py --mode hf`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_ollama.py).

Training details, evaluation and known issues: [model card](https://huggingface.co/foqunty/fitkoc-llama-lora) · [code](https://github.com/foqunty/fitkoc-finetune)
