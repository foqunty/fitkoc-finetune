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

With transformers + PEFT. The prompt is Qwen's own chat template with `tools=`, the same text the model was trained on. The model answers with `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`; send the tool result back as a `tool` message.

```python
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen3-4B-Instruct-2507"
tok = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, device_map="auto"), "foqunty/fitkoc-qwen-v4-lora")
tools = json.load(open("tools.json"))            # from the GitHub repo: data/tools.json
msgs = [{"role": "user", "content": "Erkeğim, 25 yaşındayım, boyum 180, kilom 80. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Günlük kalorim ne?"}]
ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=300, do_sample=False)[0][ids.shape[1]:]))
```

My own runs use the GGUF in Ollama; the app adds the system prompt from [`system_prompt_app.txt`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/templates/system_prompt_app.txt).

## Intended use

- Casual Turkish chat about workouts, calories and meal plans, with the four FitCoach tools run by your code.
- A small example of tool-calling fine-tuning on a free GPU.
- Out of scope: medical, injury or medication advice; other languages; tools other than these four.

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

## Citation

```bibtex
@misc{coban2026fitcoach,
  author       = {Sedat Çoban},
  title        = {FitCoach: a Turkish gym and nutrition coach with tool calling (Qwen3-4B LoRA)},
  year         = {2026},
  howpublished = {\url{https://github.com/foqunty/fitkoc-finetune}},
  note         = {Model: https://huggingface.co/foqunty/fitkoc-qwen-v4-lora}
}
```
