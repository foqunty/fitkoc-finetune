---
base_model: unsloth/Llama-3.2-3B-Instruct
library_name: peft
license: llama3.2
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

# FitCoach — Llama-3.2-3B-Instruct LoRA (Turkish gym coach with tool calling)

A LoRA adapter that turns Llama-3.2-3B-Instruct into **FitCoach**, a casual Turkish gym and nutrition coach that calls four tools instead of guessing.

[Code & evaluation](https://github.com/foqunty/fitkoc-finetune) · [Dataset](https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr) · [GGUF for Ollama](https://huggingface.co/foqunty/fitkoc-llama-gguf) · [App](https://github.com/foqunty/fitkoc-app)

## Use

```bash
ollama run hf.co/foqunty/fitkoc-llama-gguf:Q4_K_M
```

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained("foqunty/fitkoc-llama-lora", load_in_4bit=True)
```

The model was trained with one fixed Turkish system prompt and four tool schemas (`egzersiz_ara`, `antrenman_programi_olustur`, `kalori_hesapla`, `beslenme_plani_olustur`); both are in the dataset rows (`messages[0]`, `tools`). Use the Llama 3.2 chat template from this repo (`chat_template.jinja`) with `tools=`; the model answers with a JSON call `{"name": ..., "parameters": {...}}` or with plain text. The GGUF's Ollama template is different from the training template, so render the prompt with `chat_template.jinja` and use Ollama's raw mode (see `scripts/eval_ollama.py --mode hf`).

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
| Hardware / time | Tesla T4 (Colab), 17 minutes, final training loss 0.63 |

Llama 3.2's template accepts one tool call per assistant message, so parallel calls in the data were split into call → result → call → result (29 conversations).

## Evaluation

Same setup as the Qwen model (GGUF q4_k_m, Ollama, temperature 0, prompts rendered with the training template).

| | Right tool | Right arguments | Unnecessary calls | Missed calls | Format errors | Week 4 bench |
|---|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct | 4.8% | 0% | 40 / 79 | 8 / 21 | 40 | **58.7%** |
| **+ this LoRA** | **52.4%** | **9.5%** | **27 / 79** | **3 / 21** | **11** | 51.3% |

Fine-tuning taught the tool format (schema-breaking calls 40 → 11, right tool 4.8% → 52.4%) but cost 7.4 points on the general Turkish summary benchmark.

## Known issues

- Weaker than the Qwen version on safety: asked about knee pain it gives its own advice instead of clearly sending the user to a doctor.
- Calls tools too eagerly and sometimes guesses missing values instead of asking.
- Trained on a small synthetic set; unusual phrasing can still lead to a wrong tool or argument.
- Tool results depend on the small local databases in the repo.
- Not medical advice: injury, medication and illness questions are referred to a doctor.
