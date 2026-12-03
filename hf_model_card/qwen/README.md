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

# FitCoach — a Turkish gym coach that calls tools

Trained by **Sedat Çoban**.

**Qwen3-4B-Instruct fine-tuned with LoRA (Unsloth, free Colab T4) to plan workouts and meals in casual Turkish by calling four real tools.**

**In one sentence:** when the user gives all the information, base Qwen picks the right tool in 3 of 8 balanced scenarios and FitCoach in 8 of 8, and the stricter "request met" check goes from 2/11 to 6/11. The price, on the hand-written test set: 32 unnecessary calls on 79 text turns (base 5/79, more than six times as many), mostly by guessing information the user has not given yet; lenient argument accuracy did not improve (42.9% for both) and the right tool dropped from 71.4% to 57.1%. Details in [Results](#results).

**What this project shows:** fine-tuning taught a 4B model to call Turkish tools when the information is complete, and the gain and its cost are measured on two sets with a scorer that was fixed after four outside reviews. It does **not** show better coaching in general: the 79 text answers still need a person (blind sheet ready, 0/79 judged). The app adds checks that catch some of the model's mistakes (made-up values, dropped allergies); that is app code, not something the model learned.

**v4 (trained 2026-12-03, 27.8 min on a free Colab T4; [LoRA](https://huggingface.co/foqunty/fitkoc-qwen-v4-lora) · [GGUF](https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf)):** a small step in the right direction, not a fix. On the hand-written test set unnecessary calls go 32/79 → 26/79 (base 5/79), the right tool 57.1% → 71.4% (base level), lenient arguments 42.9% → 47.6% (first gain over base), follow-up questions 25.0% → 34.1%. In the scenarios it keeps 8/8 on complete info, and "request met" goes 6/11 → 7/11. What did not improve: "asks for the missing info" stays 6/8, the two calorie-gap scenarios still miss the gap, and on "only the required field" it now asks for optional info instead of calling (1/3, v3 2/3), likely because several new training conversations ask for optional fields. v4 is tested with the app prompt it was trained on. The app now runs v4 by default (fitkoc-app); v3 stays on Hugging Face as a fallback.

**v4 data:** [`data/sentetik_v4.jsonl`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/sentetik_v4.jsonl), 361 conversations from [`scripts/build_v4.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/build_v4.py). The 14 conversations that sent the calorie target to the meal plan in the same turn as the calculation now go calculate → result → plan; 84 new conversations ask first when info is missing (coach questions 34 → 84), pass on the tool's warning for unknown allergens and answer general questions without a tool; the app's system prompt is used. The one number v4 has to show: keep 8/8 on complete info and bring 32/79 unnecessary calls down. Data stats and overlap check: [`results/v4_data_stats.json`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/v4_data_stats.json).

[Dataset](https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr) · LoRA [v4](https://huggingface.co/foqunty/fitkoc-qwen-v4-lora) / [v3](https://huggingface.co/foqunty/fitkoc-qwen-lora) · GGUF for Ollama [v4](https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf) / [v3](https://huggingface.co/foqunty/fitkoc-qwen-gguf) · [App](https://github.com/foqunty/fitkoc-app) · [Training notebook](https://colab.research.google.com/github/foqunty/fitkoc-finetune/blob/main/notebooks/fitkoc_finetune_unsloth.ipynb)

**▶ Live app: [pin-hopefully-rankings-sage.trycloudflare.com](https://pin-hopefully-rankings-sage.trycloudflare.com)**. It runs on my laptop through a Cloudflare tunnel, so it works only while the laptop is on, and the address changes when the tunnel restarts. The current address is always on the [portfolio page](https://foqunty.github.io/#/fine-tune).

## Quickstart

```bash
ollama create fitkoc -f Modelfile     # the v4 GGUF + FitCoach system prompt
ollama run fitkoc --think=false "selam kral naber"
python3 scripts/demo_toolcall.py "Erkeğim, 25 yaşındayım, boyum 180 cm, kilom 80. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Günlük kalorimi hesaplar mısın?"   # full tool loop
```

![FitCoach in Ollama: the model calls kalori_hesapla with all six arguments from the message, the real tool code runs, the answer repeats its numbers](https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/results/screenshots/ollama_fitkoc_tool.png)

*[`scripts/demo_toolcall.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/demo_toolcall.py) on an Apple M4: the same loop as the app (model → tool call → real tool code → answer). Nothing is edited; every line is model or tool output.*

The model is trained with a fixed system prompt and four tool schemas. Use them as in [`scripts/eval_ollama.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_ollama.py) (`render_qwen`) or run the full app: [fitkoc-app](https://github.com/foqunty/fitkoc-app).

## What it does

```
user:      erkeğim 24 yaş 180 boy 78 kilo, haftada 4 gün spor yapıyorum, kilomu korumak istiyorum
assistant: <tool_call>{"name": "kalori_hesapla", "arguments": {"cinsiyet": "erkek", "yas": 24, "boy_cm": 180,
           "kilo_kg": 78, "aktivite": "orta", "hedef": "koru"}}</tool_call>
tool:      {"gunluk_kalori": 2750, "protein_g": 140, "karbonhidrat_g": 376, "yag_g": 76}
assistant: Kilonu korumak için günde yaklaşık 2750 kalori almalısın kanka, protein 140 g olsun.
```

| Tool | Does | Required |
|---|---|---|
| `egzersiz_ara` | exercises by muscle group / equipment / level (83 in the DB) | `kas_grubu` |
| `antrenman_programi_olustur` | weekly program for 1–7 days, gym or home, equipment, fixed days | `gun_sayisi` |
| `kalori_hesapla` | Mifflin–St Jeor × activity factor ± goal, plus macros | `cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef` |
| `beslenme_plani_olustur` | meal plan for 2–6 meals, vegan / vegetarian, allergies | `gunluk_kalori` |

The tool output above is produced by [`scripts/fitkoc_tools.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/fitkoc_tools.py) for these arguments. The same code produced every tool result in the training data: all **217 of 217** training tool calls give their recorded result again, both in this Python code ([`tests/test_tools.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/tests/test_tools.py)) and in the app's SQLite version ([fitkoc-app tests](https://github.com/foqunty/fitkoc-app/blob/main/backend/tests/test_api.py)). So the model sees the same kind of results in the app as in training.

Allergies and diet types: the finished menu is checked against **every** restriction, not only the one being replaced. An outside review found that `haric_tut: ["süt", "yumurta"]` replaced the eggs with curd cheese (a milk product); now the menu gets tofu, and if no safe replacement exists the tool says so (`kisitlara_uygun: false` plus a warning). Soy is a restriction too (vegan + soy used to give tofu with only a warning). For an allergen the tool does not know ("susam"), or a conflict it cannot fix, it returns **no menu**: `kisitlara_uygun: false` and a warning that names the restrictions it knows and says to ask a dietitian. Every combination of up to three of the nine restrictions with every diet type, calorie range and meal count is tested ([`tests/test_tools.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/tests/test_tools.py)), and the app's SQLite tool gives the same menus as this Python tool.

**In the app** ([fitkoc-app](https://github.com/foqunty/fitkoc-app), `backend/app/grounding.py`) the backend also stops made-up values, because the model still invents some: a required value the user never gave for that field (age, weight, days per week...) blocks the call and the model is told to ask, so "3 yıldır spor yapıyorum" is not 3 days a week and a swapped age and weight is not run; an invented optional value is dropped; "Veganım" adds `diyet_tipi: vegan` and every allergy the user wrote ("soya alerjim var", "süt içemiyorum", "çölyak", also unknown ones like "susam") is added to `haric_tut` if the model forgot it; when the menu is withheld the chat shows the tool's warning instead of the model's answer; calories or grams in the answer that no message contains are shown as a warning. Live example: "Kas yapmak istiyorum, program lazım" → the model called with `gun_sayisi: 4`, the call was blocked, and it asked "Haftada kaç gün gidebilirsin?". These are app checks, not something the model learned.

It asks for missing information before calling a tool, answers greetings and technique questions without tools, refuses off-topic requests and sends injury or medication questions to a doctor.

## Results

Base and fine-tuned models were run the same way: GGUF q4_k_m in Ollama on an Apple M4, temperature 0, seed 42 ([`scripts/eval_ollama.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_ollama.py)). Prompts are rendered in each model's training chat format (raw mode), so a template mismatch cannot hide or fake a skill.

- **Tool-call test**: every assistant turn of the 30 hand-written test conversations (100 turns: 21 need a tool, 79 need a text answer).
- **Week 4 benchmark**: my [Turkish summary + hallucination benchmark](https://github.com/foqunty/turkce-ozet-halusinasyon-benchmark), 150 questions, Week 4 prompt and scoring code. It checks whether fine-tuning broke a general skill.
- **Format errors** are counted separately: broken tool-call JSON, unknown tool, arguments outside the schema, empty answers.

### Scorer v2.3 (current, 2026-12-03)

An outside review found two bugs in the first scorer: it accepted `gun_sayisi: 9` (the schema allows 1–7) and it counted any text answer without a tool call as "correct", even "Satrançta at L şeklinde gider" as a reply to "selam". [Scorer v2](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_toolcall.py) checks schema ranges, no longer grades text answers automatically (they go to a [review sheet](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_ollama.py) for a person), and adds three measures: **lenient arguments** (leaving out an optional field is not an error), **invented values** (a number, day or food in a call that nobody gave) and **result carried** (after `kalori_hesapla`, the answer repeats its calories and protein). Regression tests for both bugs: [`tests/`](https://github.com/foqunty/fitkoc-finetune/blob/main/tests/). v2.1, after a second review: a request without "?" ("boyunu ve kilonu yaz") also counts as asking for info, and the end-to-end result is split in two (below). The saved raw model outputs were scored again; no model was re-run for these tables. Earlier v2 numbers stay in the result files and in the git history.

v2.2, after a third review that kept the real tool call and result of a saved run and changed only the final answer: "Satrançta at L şeklinde gider" after an exercise search, "Günde 134 kalori ve 2350 gram protein" (units swapped) and "Bu plan 2450 kalori değildir" (a negated calorie gap) all counted as "request met". Now the answer has to name at least one exercise or food from the tool result, write the calories as calories and the protein as grams, and state the plan's calories in a sentence without a negation together with the target or the gap. A request like "...söylersen hesaplayabilirim" now also counts as asking for info. All of these are regression tests in [`tests/test_scenarios_e2e.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/tests/test_scenarios_e2e.py). Rescoring the saved outputs changed two numbers: base Qwen's follow-up question rate on the test set, 86.4% → 88.6%, and base Llama's "request met" in the scenarios, 2/11 → 1/11 (the tool returned "Superman" for the back, the answer listed "Yaylı kemer çekme" fifteen times).

v2.3, after a fourth review: an answer that gives the right calories and protein and then recommends other ones ("...ama sen 1500 kcal ve 30 g protein al") no longer counts as result carried (another calorie value 500+ or another protein value more than 10 % off). Rescoring changed no number. What the scorer still cannot judge: an answer that names a tool exercise and then gives bad advice ("Lateral raise yapma. En iyi hareket satrançtır." passes "request met"). That needs a person; see the blind review in Limitations.

**Hand-written test set** (100 turns, tool results recomputed with the current tool code so they match the app):

| Model | Right tool | Right args (strict) | Right args (lenient) | Missed calls | Unnecessary calls | Follow-up question | Calls with invented values | Format errors |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B base | **71.4%** | 0% | 42.9% | 6 / 21 | **5 / 79** | **88.6%** | 16 / 20 | **0** |
| Qwen3-4B + LoRA (v3) | 57.1% | **28.6%** | 42.9% | **4 / 21** | 32 / 79 | 25.0% | 19 / 49 | 2 |
| Qwen3-4B + LoRA (v4) | **71.4%** | **33.3%** | **47.6%** | **3 / 21** | 26 / 79 | 34.1% | 16 / 44 | 1 |
| Llama-3.2-3B base | 4.8% | 0% | 4.8% | 8 / 21 | 37 / 79 | 29.5% | 24 / 50 | 38 |
| Llama-3.2-3B + LoRA | **52.4%** | **9.5%** | **38.1%** | **3 / 21** | **28 / 79** | **34.1%** | **7 / 46** | **11** |

Text answers on the 79 turns that need no tool are not graded yet: the review sheet is ready, 0 of 79 are judged by a person so far. The test set is also unbalanced: 14 of its 21 tool turns are `antrenman_programi_olustur` and only 1 is `egzersiz_ara`. So there is a second set.

**Balanced scenarios** ([25 scenarios](https://github.com/foqunty/fitkoc-finetune/blob/main/data/eval_senaryolar.jsonl), written by an AI assistant for evaluation only and never trained on; every tool gets "info missing", "info complete" and "only the required field" cases, plus text-only turns). The end-to-end check runs the model's **own** tool call with the real tool code, feeds the result back and checks the final answer ([`scripts/eval_scenarios.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/eval_scenarios.py), outputs in [`results/scenarios/`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/scenarios/)):

| Model | Right tool (11 calls) | Right args (lenient) | Missed calls | Unnecessary calls (14) | Asks for the missing info (8) | Calls with invented values | End-to-end: tool ran + text answer (11) | End-to-end: request met (11) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B base | 27.3% | 27.3% | 8 / 11 | **0 / 14** | **8 / 8** | 0 / 3 | 3 / 11 | 2 / 11 |
| Qwen3-4B + LoRA (v3) | **90.9%** | **81.8%** | **1 / 11** | 2 / 14 | 6 / 8 | 1 / 12 | **10 / 11** | **6 / 11** |
| Qwen3-4B + LoRA (v4) | 81.8% | **81.8%** | 2 / 11 | 2 / 14 | 6 / 8 | 1 / 11 | 9 / 11 | **7 / 11** |
| Llama-3.2-3B base | 36.4% | 27.3% | 2 / 11 | 11 / 14 | 0 / 8 | 7 / 20 | 3 / 11 | 1 / 11 |
| Llama-3.2-3B + LoRA | **81.8%** | **72.7%** | **0 / 11** | **5 / 14** | **3 / 8** | **3 / 16** | **8 / 11** | **4 / 11** |

- **Asks for the missing info**: the model answers in text, asks something ("?" or a request like "boyunu ve kilonu yaz"), and the question is about a field that is really missing (age is not counted when the user already gave it).
- **Tool ran + text answer**: the model's call ran without an error, the model wrote a text answer, and after `kalori_hesapla` the answer repeats the tool's calories (as calories) and protein (as grams). This does not say the user got what they asked for.
- **Request met**: also the right tool, every argument the user gave is in the call with the right value, nothing invented, the answer names at least one exercise or food from the tool result, and if the nutrition plan is more than 10 % off the calories the user asked for, the answer says so.

v3 goes from 10/11 to 6/11 on "request met". The four runs that ran but failed: `kal-tam-2` sends `aktivite: orta` for "haftada 1-2 gün yürüyorum" (gold `az`), the tool computes from that, and the answer copies the wrong number correctly. `egz-tam-2` leaves out `seviye: baslangic` although the user said "yeni başladım". `bes-tam-1` / `bes-tam-2` ask for 2100 / 2900 kcal, the tool returns a plan of about 2450 kcal for both, and the answer does not mention the gap. Regression tests: [`tests/test_scenarios_e2e.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/tests/test_scenarios_e2e.py). The calorie gap is planned for v4, see [`docs/v4_data_plan.md`](https://github.com/foqunty/fitkoc-finetune/blob/main/docs/v4_data_plan.md). Under the same rule base Qwen meets 2 of 11, so v3 still leads.

**The app's system prompt.** The model was trained and evaluated with the system prompt of the training data ("Sen FitKoç adında ..."); the app now says "FitCoach" and adds who trained it. Running v3 on the 25 scenarios with the app's prompt ([`data/templates/system_prompt_app.txt`](https://github.com/foqunty/fitkoc-finetune/blob/main/data/templates/system_prompt_app.txt), [`results/scenarios/qwen3-4b-fitkoc_app-prompt.json`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/scenarios/qwen3-4b-fitkoc_app-prompt.json)) gives the same numbers: 90.9% right tool, 6/8 asks for missing info, 10/11 ran, 6/11 request met.

**What the two sets say together.** Base Qwen is careful: it asks for the missing info (8/8), but it also asks when everything is already given ("Cinsiyet: Erkek (zaten vermişsin, güzel) ..."), so it misses 8 of 11 calls in the scenarios. v3 picks the right tool when the info is there (8/8 on "info complete") and copies the tool's numbers into the answer, but it calls too early when info is missing. 31 of its 32 unnecessary calls on the test set are on turns where the coach asks for info, and it fills the gap with invented values (days, calorie targets, age/height/weight). The cause is in the training data: only 45 of 510 coach turns there are questions. The v4 data adds ask-first conversations for this; v4 (above) cuts unnecessary calls from 32/79 to 26/79, still far from base's 5/79.

**Base vs v3, same scenario** (full outputs in `results/scenarios/`):

| User | Qwen3-4B base | Qwen3-4B + LoRA (v3) |
|---|---|---|
| "Erkeğim, 28 yaşındayım, 182 boy 84 kilo. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Kalorimi hesaplar mısın?" | Lists the data back and asks for it again: "Cinsiyet: Erkek (zaten vermişsin, güzel) · Yaş: 28 (vermişsin) ..." No tool call. | `kalori_hesapla(erkek, 28, 182, 84, orta, kilo_ver)` → tool: 2350 kcal, 134 g protein → "Kilo vermek için günde yaklaşık 2350 kalori kanka, protein 134 g." |
| "Kas yapmak istiyorum, salona yazıldım, program lazım" | Asks for level, equipment and days. ✓ | `antrenman_programi_olustur(gun_sayisi=4, ...)`: 4 days were never said ✗ |
| "Günde 2100 kalorilik, 4 öğünlük bir beslenme planı yazar mısın?" | `beslenme_plani_olustur(2100, 4)` ✓ | `beslenme_plani_olustur(2100, 4)` ✓; the plan is ≈2450 kcal and the answer does not say so ✗ |

### Scorer v1 (history, published on 2026-12-03 morning)

Kept as it was published. Do not compare these numbers with scorer v2: v1 counted every text answer without a call as correct. Tool and argument columns are the same under both scorers because no model output hit a schema range.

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

Per-run numbers, both scorers: [`results/ollama/table.md`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/ollama/table.md). Exact model digests, data and code revisions: [`results/run_metadata.json`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/run_metadata.json). The answers themselves contain text from the hidden Week 4 set and are not published.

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
results/         loss plots, run settings, evaluation summaries, data checks, run metadata
docs/            reading notes, token mask demo, v4 data plan
tests/           scorer regression tests, tool parity (217/217) + diet restriction tests, training-text tests (python3 -m unittest discover -s tests)
```

```bash
python3 scripts/txt2jsonl.py --check data/sentetik.jsonl                    # validate a dataset
python3 scripts/build_sentetik.py                                           # rebuild the synthetic set
python3 scripts/eval_ollama.py --name ft --model hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M --tool-only   # tool-call test
python3 scripts/eval_scenarios.py --name ft --model hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M   # scenarios + end-to-end
python3 scripts/build_v4.py                                                 # rebuild the v4 training set
python3 scripts/eval_ollama.py --name v4 --model hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M --tool-only --system-file data/templates/system_prompt_app.txt   # v4, with its prompt
python3 scripts/eval_ollama.py --rescore                                    # score saved outputs again
python3 scripts/check_training_data.py                                      # leakage check + v4 split
python3 -m unittest discover -s tests                                       # tests
```

The tool-call test and the scenarios need only Ollama and the standard library. The Week 4 benchmark part needs the Week 4 checkout (`WEEK4_DIR`).

## Limitations

- Trained on 277 synthetic conversations; phrasing outside that range can still trigger a wrong tool or a wrong argument.
- Tool results come from small local databases, not from a nutritionist.
- The name: the model was trained with "FitKoç" in its system prompt; the app, the Modelfile and the cards now call it **FitCoach**. All test-set numbers were measured with the training prompt; the 25 scenarios run with the app's prompt give the same numbers (see Results).
- Not medical advice. The model is trained to refer injuries, medication, pregnancy and illness to a doctor.
- The fine-tuned model calls tools too early when info is missing and fills the gap with invented values (see Results). The app blocks those calls (see above), but the model itself still tries. v4 data plan: [`docs/v4_data_plan.md`](https://github.com/foqunty/fitkoc-finetune/blob/main/docs/v4_data_plan.md).
- The hand-written test set is small and unbalanced (21 tool turns, 14 of them one tool). The balanced scenarios are AI-written. Text answers are not graded automatically. A blind side-by-side sheet for the 79 text turns (base vs v4 by default, `make v3` for base vs v3; model names hidden, random order per row) is made by [`scripts/blind_review.py`](https://github.com/foqunty/fitkoc-finetune/blob/main/scripts/blind_review.py); it is not filled in yet. The sheets hold test conversations and are not in git; in a fresh clone run `python3 scripts/eval_ollama.py --name qwen3-4b-base --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --tool-only --test data/sohbetler_live_tools.jsonl --key tool_call_live_tools`, the same with `--name qwen3-4b-fitkoc-v4 --model hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M --system-file data/templates/system_prompt_app.txt`, then `python3 scripts/blind_review.py make v4` (79 rows).
- Test data check: no test conversation is a near-copy of a training conversation (highest character 3-gram similarity 0.38, [`results/data_checks.json`](https://github.com/foqunty/fitkoc-finetune/blob/main/results/data_checks.json)). Which tokens are trained: [`docs/token_mask_demo.md`](https://github.com/foqunty/fitkoc-finetune/blob/main/docs/token_mask_demo.md).

## License

MIT. The base model follows the [Qwen license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
