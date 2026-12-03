# Reading notes (Tasks 5 and 6)

## Task 5 — Unsloth: Fine-tuning LLMs Guide

Source: [unsloth.ai/docs/get-started/fine-tuning-llms-guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) and its [LoRA hyperparameters page](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide).

**Summary.** The guide recommends starting from a small *instruct* model, because it already knows the chat template and needs less data than a base model, and trying LoRA/QLoRA before full fine-tuning. QLoRA (4-bit) is slightly less accurate than 16-bit LoRA but uses over 75% less VRAM, so it is the default starting point on a free GPU. Suggested settings: r = 16 or 32, lora_alpha equal to r or 2×r, learning rate 2e-4, 1–3 epochs, all attention and MLP projections as target modules, and an effective batch of about 16. Data quality matters more than size, and training only on the assistant's answers (`train_on_responses_only`) gives a small accuracy gain. A training loss around 0.5–1.0 is a good sign; below 0.2 usually means overfitting, which you fix with fewer epochs, more weight decay or dropout, or a lower alpha.

**One idea I applied.** I trained **only on the assistant turns** (`train_on_responses_only`). In my data most tokens are the system prompt, the four tool schemas (~1,200 tokens) and tool results that my code produced, not the model. If the loss included them, the model would spend its capacity memorising the schemas and the JSON results; with the mask it only learns what FitCoach should say or which tool call it should write. I also used lora_alpha = 2 × r (r = 16, alpha = 32) as the guide suggests for a small dataset (277 conversations), and kept 3 epochs, the top of the recommended range.

## Task 6 — allenai/open-instruct (Tülu 3)

Sources: [github.com/allenai/open-instruct](https://github.com/allenai/open-instruct), the [Tülu 3 blog](https://allenai.org/blog/tulu-3-technical) and the benchmark tables on the [Llama-3.1-Tulu-3-8B](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B) and [70B](https://huggingface.co/allenai/Llama-3.1-Tulu-3-70B) model cards.

**1. Which benchmarks went up, which went down?** (8B: SFT → DPO → RLVR)

| Benchmark | SFT | DPO | RLVR (final) |
|---|---|---|---|
| Average | 60.4 | 64.4 | 64.8 |
| GSM8K | 76.2 | 84.3 | 87.6 |
| MATH | 31.5 | 42.0 | 43.7 |
| IFEval | 72.8 | 81.1 | 82.4 |
| AlpacaEval 2 | 12.4 | 33.5 | 34.5 |
| TruthfulQA | 46.8 | 56.1 | 55.0 |
| HumanEval | 86.2 | 83.9 | 83.9 |
| BBH | 67.9 | 65.8 | 66.0 |
| Safety | 93.1 | 87.2 | 85.5 |

Math, instruction following and chat quality went up at every stage; coding (HumanEval), BBH and safety went down, and PopQA stayed flat (29.3 → 29.1). The 70B model shows the same pattern (average 72.6 → 75.9 → 76.0, safety 94.4 → 89.0 → 88.3).

**2. What drove the gains?** Mostly the **stage**: SFT → DPO gives the biggest jump (+4.0 average at 8B, +3.3 at 70B; AlpacaEval 2 +21 points), helped by on-policy preference data (answers sampled from their own SFT model). RLVR adds little to the average (+0.4 / +0.1) but targets exactly the skills with a verifiable reward: MATH +1.7, GSM8K +3.3, IFEval +1.3. The **data mix** matters inside each stage: ~939k SFT prompts, 43% synthetic, with persona-based synthetic data written for math, coding and precise instruction following, and decontamination against the eval sets. **Model size** lifts every score (final average 64.8 vs 76.0) but does not change which stage helps.

**3. What do we take for our fine-tune?**
- A fine-tune trades skills: a gain on the target task can cost general ability. So I evaluate base vs fine-tuned on both the tool-call test and the Week 4 summary benchmark, and count format errors separately.
- Verifiable rewards fit tool calling very well: valid JSON, correct tool name, schema-valid and exact-match arguments can all be checked by code (my `eval_toolcall.py` already does this). A next step would be DPO/RL on these signals instead of more SFT data.
- Generate targeted synthetic data for the weak skill (like their persona data) and keep the human-written set strictly out of training, as their decontamination rule does.
