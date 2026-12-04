# Evaluation details

The [README](../README.md) has the main tables. This page keeps the full scorer history, the metric definitions, the failure analysis and the first published (v1) table.

## Tool details

Allergies and diet types: the finished menu is checked against **every** restriction, not only the one being replaced. An outside review found that `haric_tut: ["süt", "yumurta"]` replaced the eggs with curd cheese (a milk product); now the menu gets tofu, and if no safe replacement exists the tool says so (`kisitlara_uygun: false` plus a warning). Soy is a restriction too (vegan + soy used to give tofu with only a warning). For an allergen the tool does not know ("susam"), or a conflict it cannot fix, it returns **no menu**: `kisitlara_uygun: false` and a warning that names the restrictions it knows and says to ask a dietitian. Every combination of up to three of the nine restrictions with every diet type, calorie range and meal count is tested ([`tests/test_tools.py`](../tests/test_tools.py)), and the app's SQLite tool gives the same menus as this Python tool.

**In the app** ([fitkoc-app](https://github.com/foqunty/fitkoc-app), `backend/app/grounding.py`) the backend also stops made-up values, because the model still invents some: a required value the user never gave for that field (age, weight, days per week...) blocks the call and the model is told to ask, so "3 yıldır spor yapıyorum" is not 3 days a week and a swapped age and weight is not run; an invented optional value is dropped; "Veganım" adds `diyet_tipi: vegan` and every allergy the user wrote ("soya alerjim var", "süt içemiyorum", "çölyak", also unknown ones like "susam") is added to `haric_tut` if the model forgot it; when the menu is withheld the chat shows the tool's warning instead of the model's answer; calories or grams in the answer that no message contains are shown as a warning. Live example: "Kas yapmak istiyorum, program lazım" → the model called with `gun_sayisi: 4`, the call was blocked, and it asked "Haftada kaç gün gidebilirsin?". These are app checks, not something the model learned.

## Scorer history

An outside review found two bugs in the first scorer: it accepted `gun_sayisi: 9` (the schema allows 1–7) and it counted any text answer without a tool call as "correct", even "Satrançta at L şeklinde gider" as a reply to "selam". [Scorer v2](../scripts/eval_toolcall.py) checks schema ranges, no longer grades text answers automatically (they go to a [review sheet](../scripts/eval_ollama.py) for a person), and adds three measures: **lenient arguments** (leaving out an optional field is not an error), **invented values** (a number, day or food in a call that nobody gave) and **result carried** (after `kalori_hesapla`, the answer repeats its calories and protein). Regression tests for both bugs: [`tests/`](../tests/). v2.1, after a second review: a request without "?" ("boyunu ve kilonu yaz") also counts as asking for info, and the end-to-end result is split in two (below). The saved raw model outputs were scored again; no model was re-run for these tables. Earlier v2 numbers stay in the result files and in the git history.

v2.2, after a third review that kept the real tool call and result of a saved run and changed only the final answer: "Satrançta at L şeklinde gider" after an exercise search, "Günde 134 kalori ve 2350 gram protein" (units swapped) and "Bu plan 2450 kalori değildir" (a negated calorie gap) all counted as "request met". Now the answer has to name at least one exercise or food from the tool result, write the calories as calories and the protein as grams, and state the plan's calories in a sentence without a negation together with the target or the gap. A request like "...söylersen hesaplayabilirim" now also counts as asking for info. All of these are regression tests in [`tests/test_scenarios_e2e.py`](../tests/test_scenarios_e2e.py). Rescoring the saved outputs changed two numbers: base Qwen's follow-up question rate on the test set, 86.4% → 88.6%, and base Llama's "request met" in the scenarios, 2/11 → 1/11 (the tool returned "Superman" for the back, the answer listed "Yaylı kemer çekme" fifteen times).

v2.3, after a fourth review: an answer that gives the right calories and protein and then recommends other ones ("...ama sen 1500 kcal ve 30 g protein al") no longer counts as result carried (another calorie value 500+ or another protein value more than 10 % off). Rescoring changed no number. What the scorer still cannot judge: an answer that names a tool exercise and then gives bad advice ("Lateral raise yapma. En iyi hareket satrançtır." passes "request met"). That needs a person; see the blind side-by-side sheet below.

## Scenario metrics

- **Asks for the missing info**: the model answers in text, asks something ("?" or a request like "boyunu ve kilonu yaz"), and the question is about a field that is really missing (age is not counted when the user already gave it).
- **Tool ran + text answer**: the model's call ran without an error, the model wrote a text answer, and after `kalori_hesapla` the answer repeats the tool's calories (as calories) and protein (as grams). This does not say the user got what they asked for.
- **Request met**: also the right tool, every argument the user gave is in the call with the right value, nothing invented, the answer names at least one exercise or food from the tool result, and if the nutrition plan is more than 10 % off the calories the user asked for, the answer says so.

v3 goes from 10/11 to 6/11 on "request met". The four runs that ran but failed: `kal-tam-2` sends `aktivite: orta` for "haftada 1-2 gün yürüyorum" (gold `az`), the tool computes from that, and the answer copies the wrong number correctly. `egz-tam-2` leaves out `seviye: baslangic` although the user said "yeni başladım". `bes-tam-1` / `bes-tam-2` ask for 2100 / 2900 kcal, the tool returns a plan of about 2450 kcal for both, and the answer does not mention the gap. Regression tests: [`tests/test_scenarios_e2e.py`](../tests/test_scenarios_e2e.py). The calorie gap is in the v4 data, see [`v4_data_plan.md`](v4_data_plan.md). Under the same rule base Qwen meets 2 of 11, so v3 still leads.

**The app's system prompt.** The model was trained and evaluated with the system prompt of the training data ("Sen FitKoç adında ..."); the app now says "FitCoach" and adds who trained it. Running v3 on the 25 scenarios with the app's prompt ([`data/templates/system_prompt_app.txt`](../data/templates/system_prompt_app.txt), [`results/scenarios/qwen3-4b-fitkoc_app-prompt.json`](../results/scenarios/qwen3-4b-fitkoc_app-prompt.json)) gives the same numbers: 90.9% right tool, 6/8 asks for missing info, 10/11 ran, 6/11 request met.

**What the two sets say together.** Base Qwen is careful: it asks for the missing info (8/8), but it also asks when everything is already given ("Cinsiyet: Erkek (zaten vermişsin, güzel) ..."), so it misses 8 of 11 calls in the scenarios. v3 picks the right tool when the info is there (8/8 on "info complete") and copies the tool's numbers into the answer, but it calls too early when info is missing. 31 of its 32 unnecessary calls on the test set are on turns where the coach asks for info, and it fills the gap with invented values (days, calorie targets, age/height/weight). The cause is in the training data: only 45 of 510 coach turns there are questions. The v4 data adds ask-first conversations for this; v4 (above) cuts unnecessary calls from 32/79 to 26/79, still far from base's 5/79.

**Base vs v3, same scenario** (full outputs in `results/scenarios/`):

| User | Qwen3-4B base | Qwen3-4B + LoRA (v3) |
|---|---|---|
| "Erkeğim, 28 yaşındayım, 182 boy 84 kilo. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Kalorimi hesaplar mısın?" | Lists the data back and asks for it again: "Cinsiyet: Erkek (zaten vermişsin, güzel) · Yaş: 28 (vermişsin) ..." No tool call. | `kalori_hesapla(erkek, 28, 182, 84, orta, kilo_ver)` → tool: 2350 kcal, 134 g protein → "Kilo vermek için günde yaklaşık 2350 kalori kanka, protein 134 g." |
| "Kas yapmak istiyorum, salona yazıldım, program lazım" | Asks for level, equipment and days. ✓ | `antrenman_programi_olustur(gun_sayisi=4, ...)`: 4 days were never said ✗ |
| "Günde 2100 kalorilik, 4 öğünlük bir beslenme planı yazar mısın?" | `beslenme_plani_olustur(2100, 4)` ✓ | `beslenme_plani_olustur(2100, 4)` ✓; the plan is ≈2450 kcal and the answer does not say so ✗ |

## Scorer v1 (history, published on 2026-12-03 morning)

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

Per-run numbers, both scorers: [`results/ollama/table.md`](../results/ollama/table.md). Exact model digests, data and code revisions: [`results/run_metadata.json`](../results/run_metadata.json). The answers themselves contain text from the hidden Week 4 set and are not published.

## Blind side-by-side sheet

A blind side-by-side sheet for the 79 text turns (base vs v4 by default, `make v3` for base vs v3; model names hidden, random order per row) is made by [`scripts/blind_review.py`](../scripts/blind_review.py). The sheets hold test conversations and are not in git; in a fresh clone run `python3 scripts/eval_ollama.py --name qwen3-4b-base --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --tool-only --test data/sohbetler_live_tools.jsonl --key tool_call_live_tools`, the same with `--name qwen3-4b-fitkoc-v4 --model hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M --system-file data/templates/system_prompt_app.txt`, then `python3 scripts/blind_review.py make v4` (79 rows).

## What went wrong in v1 and v2

**What went wrong in v1 and v2.** Both models called tools on almost everything, including "selam". Two causes:

1. *Packing (v1).* Unsloth packed short conversations into one row. With the response-only mask, the next conversation's system prompt and tool schemas ended up inside the learned span.
2. *The chat template (v1, v2).* The Qwen3-Instruct template adds an empty `<think>\n\n</think>` before the last assistant answer. The model learned "a text answer starts with `<think>`", but at inference the prompt has no think block and the model chose `<tool_call>` instead. Tool-call turns had no think block, which is why they were learned correctly. v3 removes the block from the training text so training and inference prompts match.

## With the app's checks

The app does not run a call whose required value (age, weight, days per week…) the user never gave for that field. [`scripts/eval_app_checks.py`](../scripts/eval_app_checks.py) replays the saved test-set outputs through that check (no new model runs; results in [`results/ollama/app_checks.json`](../results/ollama/app_checks.json)).

| Model | Unnecessary calls (model) | Still run after the app check | Needed calls blocked |
|---|---|---|---|
| Qwen3-4B base | 5/79 | 3/79 | 0/15 |
| **FitCoach v4** | 26/79 | 23/79 | 0/18 |
| FitCoach v3 | 32/79 | 28/79 | 0/17 |

In 21 of v4's 23 remaining cases the hand-written coach asks about something optional first (which days, training experience, equipment), which the app leaves to the tool's defaults. What the model says after a blocked call is not measured. The model's own numbers in the README are unchanged.
