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

# FitKoç — a Turkish gym coach that calls tools

Trained by **Sedat Çoban** (NEXA Fellowship, Week 5).

**Qwen3-4B-Instruct fine-tuned with LoRA (Unsloth, free Colab T4) to plan workouts and meals in casual Turkish by calling four real tools.**

[Dataset](https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr) · [LoRA](https://huggingface.co/foqunty/fitkoc-qwen-lora) · [GGUF for Ollama](https://huggingface.co/foqunty/fitkoc-qwen-gguf) · [App](https://github.com/foqunty/fitkoc-app) · [Training notebook](https://colab.research.google.com/github/foqunty/fitkoc-finetune/blob/main/notebooks/fitkoc_finetune_unsloth.ipynb)

NEXA Fellowship, Week 5: **data → fine-tune → evaluation → product.**

## Quickstart

```bash
ollama create fitkoc -f Modelfile     # the GGUF + FitKoç system prompt
ollama run fitkoc --think=false "selam kral naber"
```

The model is trained with a fixed system prompt and four tool schemas. Use them as in [`scripts/eval_ollama.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_ollama.py) (`render_qwen`) or run the full app: [fitkoc-app](https://github.com/foqunty/fitkoc-app).

## What it does

```
user:      erkeğim 24 yaş 180 boy 78 kilo, haftada 4 gün spor yapıyorum, kilomu korumak istiyorum
assistant: <tool_call>{"name": "kalori_hesapla", "arguments": {"cinsiyet": "erkek", "yas": 24, "boy_cm": 180,
           "kilo_kg": 78, "aktivite": "orta", "hedef": "koru"}}</tool_call>
tool:      {"gunluk_kalori": 2750, "protein_g": 140, "karbonhidrat_g": 381, "yag_g": 76}
assistant: Kilonu korumak için günde yaklaşık 2750 kalori almalısın kanka, protein 140 g olsun.
```

| Tool | Does | Required |
|---|---|---|
| `egzersiz_ara` | exercises by muscle group / equipment / level (83 in the DB) | `kas_grubu` |
| `antrenman_programi_olustur` | weekly program for 1–7 days, gym or home, equipment, fixed days | `gun_sayisi` |
| `kalori_hesapla` | Mifflin–St Jeor × activity factor ± goal, plus macros | `cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef` |
| `beslenme_plani_olustur` | meal plan for 2–6 meals, vegan / vegetarian, allergies | `gunluk_kalori` |

It asks for missing information before calling a tool, answers greetings and technique questions without tools, refuses off-topic requests and sends injury or medication questions to a doctor.

## Results

Base and fine-tuned models were run the same way: GGUF q4_k_m in Ollama on an Apple M4, temperature 0, seed 42 ([`scripts/eval_ollama.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_ollama.py)). Prompts are rendered in each model's training chat format (raw mode), so a template mismatch cannot hide or fake a skill.

- **Tool-call test**: every assistant turn of the 30 hand-written test conversations (100 turns: 21 need a tool, 79 need a text answer).
- **Week 4 benchmark**: my [Turkish summary + hallucination benchmark](https://github.com/foqunty/turkce-ozet-halusinasyon-benchmark), 150 questions, Week 4 prompt and scoring code. It checks whether fine-tuning broke a general skill.
- **Format errors** are counted separately: broken tool-call JSON, unknown tool, arguments outside the schema, empty answers.

| Model | Right tool | Right arguments | Unnecessary calls | Missed calls | Format errors (tool) | Week 4 bench | Made-up numbers (bench) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B base | **71.4%** | 0% | **4 / 79** | 6 / 21 | **0** | 2.0% | 43% |
| Qwen3-4B + LoRA (v3) | 57.1% | **28.6%** | 32 / 79 | **4 / 21** | 2 | **15.3%** | **3%** |
| Llama-3.2-3B base | 4.8% | 0% | 40 / 79 | 8 / 21 | 40 | **58.7%** | 0% |
| Llama-3.2-3B + LoRA | **52.4%** | **9.5%** | **27 / 79** | **3 / 21** | **11** | 51.3% | 0% |

**What went up, what went down, why**

- **Arguments.** Neither base model filled a single call exactly right (0%). Base Qwen writes valid calls but guesses values the user never gave (`hedef: kilo_al` instead of `koru`, 5 meals instead of 4, `aktivite: orta` instead of `az`). Base Llama writes numbers and lists as strings (`"2500"`, `"[\"Pazartesi\"]"`), misspells enum values (`"ortaa"`) and adds fields nobody asked for. After fine-tuning, Qwen gets 28.6% of calls exactly right and Llama 9.5%. "Exactly right" is strict: every argument must equal the hand-written gold call.
- **Llama learned the format.** Base Llama produced 40 calls that broke the schema; the fine-tuned one 11. Right-tool rate went from 4.8% to 52.4%.
- **Unnecessary calls (fine-tuned Qwen 32/79).** In the hand-written set the coach asks one question at a time ("Cinsiyetin ne?", "Sehpa var mı?"). The fine-tuned models often call the tool as soon as the required argument is known (for example `gun_sayisi`), which is sometimes reasonable, and sometimes they invent missing values ("Zayıflamak istiyorum" → `kalori_hesapla` with a made-up age and height). Base Qwen almost never calls a tool when it should not, but it also never fills the arguments correctly.
- **Week 4 benchmark.** Base Qwen3-4B (q4) rewrites the facts it should keep: 43% of its summaries contain a number that is not in the text ("10 Kasım 2026" → "2027") and it drops names ("Defne Ertaş" → "bir görevli"). After fine-tuning, made-up numbers fall to 3% and accuracy rises from 2% to 15.3%. The training data teaches the model to copy numbers from a tool result into the answer word for word, which carries over to summaries. Llama lost 7.4 points (58.7% → 51.3%): the usual cost of fine-tuning a small model on a narrow task, like the MIHENK and TR-MMLU examples in the course.
- Base Llama's 58.7% matches the 59% measured for the same model in Week 4, which is a check that the evaluation is set up the same way.

Per-run numbers: [`results/ollama/`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/ollama/). The answers themselves contain text from the hidden Week 4 set and are not published.

## Data

| Split | Source | Conversations | With tool calls |
|---|---|---|---|
| `test` | written by hand, no AI | 30 | 17 (57%) |
| `train` | synthetic, Claude Opus 5.5 ([prompt](https://github.com/foqunty/fitkoc-finetune/blob/main/data/sentetik_src/PROMPT.md)) | 277 | 165 (60%) |

- The model wrote only user turns, coach turns and tool calls. Every tool call was executed by [`scripts/fitkoc_tools.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/fitkoc_tools.py) on the [tool data](https://github.com/foqunty/fitkoc-finetune/blob/main/data/db/), so tool results and the numbers in the answers are real.
- Checks: a validator for schema, arguments, call/result order, duplicates and broken Turkish characters ([`scripts/txt2jsonl.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/txt2jsonl.py)), plus 50 synthetic conversations read by hand: 28 ok, 22 fixed, 0 deleted. Top errors were robotic refusals, calling a tool without asking the user's level, and missing gram amounts ([check report](https://github.com/foqunty/fitkoc-finetune/blob/main/data/inceleme/RAPOR.md)).
- The hand-written set is only used for testing.

## Training

| | Qwen v1 | Qwen v2 | **Qwen v3** | **Llama** |
|---|---|---|---|---|
| Base | Qwen3-4B-Instruct-2507 | same | same | Llama-3.2-3B-Instruct |
| LoRA r / alpha | 16 / 32 | 16 / 32 | 16 / 32 | 16 / 32 |
| Learning rate | 2e-4 | 2e-4 | 2e-4 | 2e-4 |
| Epochs | 3 | 2 | 2 | 2 |
| Packing | on | off | off | off |
| Empty `<think>` block in training text | yes | yes | removed | – |
| Time / GPU | 36 min, T4 | 22 min, T4 | 22 min, T4 | 17 min, T4 |
| Final loss | 0.21 | 0.51 | 0.46 | 0.63 |
| On HF | replaced by v3 | replaced by v3 | [LoRA](https://huggingface.co/foqunty/fitkoc-qwen-lora) · [GGUF](https://huggingface.co/foqunty/fitkoc-qwen-gguf) | [LoRA](https://huggingface.co/foqunty/fitkoc-llama-lora) · [GGUF](https://huggingface.co/foqunty/fitkoc-llama-gguf) |

Llama 3.2's chat template accepts only one tool call per assistant message, so for Llama parallel calls were split into call → result → call → result (29 conversations).

Settings shared by all runs: QLoRA on all attention and MLP projections, max_seq_length 4096, batch 2 × grad accumulation 4, AdamW 8-bit, loss on assistant turns only (`train_on_responses_only`). Loss plots: [`results/`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/).

**What went wrong in v1 and v2.** Both models called tools on almost everything, including "selam". Two causes:

1. *Packing (v1).* Unsloth packed short conversations into one row. With the response-only mask, the next conversation's system prompt and tool schemas ended up inside the learned span.
2. *The chat template (v1, v2).* The Qwen3-Instruct template adds an empty `<think>\n\n</think>` before the last assistant answer. The model learned "a text answer starts with `<think>`", but at inference the prompt has no think block and the model chose `<tool_call>` instead. Tool-call turns had no think block, which is why they were learned correctly. v3 removes the block from the training text so training and inference prompts match.

## Repository

```
data/            hand-written set, synthetic sources, tool schemas, tool databases, review
scripts/         validator, tool code, synthetic builder, evaluation (Colab + Ollama)
notebooks/       Unsloth training notebook, evaluation notebook
results/         loss plots, run settings, evaluation summaries
docs/            reading notes (Unsloth guide, open-instruct / Tülu 3)
```

```bash
python3 scripts/txt2jsonl.py --check data/sentetik.jsonl                    # validate a dataset
python3 scripts/build_sentetik.py                                           # rebuild the synthetic set
python3 scripts/eval_ollama.py --name ft --model hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M   # evaluate
```

## Limitations

- Trained on 277 synthetic conversations; phrasing outside that range can still trigger a wrong tool or a wrong argument.
- Tool results come from small local databases, not from a nutritionist.
- Not medical advice. The model is trained to refer injuries, medication, pregnancy and illness to a doctor.

## License

MIT. The base model follows the [Qwen license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
