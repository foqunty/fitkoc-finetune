# v4 data plan (trained 2026-12-03, results in the README)

Built from the scorer v2 error distribution of v3 (hand-written test set with recomputed tool results, plus the 25 balanced scenarios). The goal for v4 is **fewer unnecessary calls and fewer invented values, without losing the calls v3 already gets right**.

## What v3 gets wrong

| Finding | Number | Where it comes from |
|---|---|---|
| Unnecessary calls happen where the coach should ask a question | 31 of 32 unnecessary calls are on turns where the hand-written coach asks for info | Training data: only 45 of 510 assistant turns are questions, and the first coach answer is a tool call in 146 of 277 conversations. In the test set 44 of 100 turns ask for info. |
| Invented `gunler` (days) | 20 calls | The model fills `gunler` with standard days ("pazartesi, çarşamba, cuma") nobody gave. |
| Invented `gunluk_kalori` in `beslenme_plani_olustur` | 15 calls | 14 training conversations call `kalori_hesapla` and `beslenme_plani_olustur` **in the same turn**, so the calorie target of the plan cannot come from the tool result and is guessed. |
| Invented body data in `kalori_hesapla` (`yas`, `boy_cm`, `kilo_kg`) | 8 calls each | "Kilo vermek istiyorum" → a call with a made-up age, height and weight. |
| Calls with a missing required field | 1 of 8 "eksik" scenarios (`kalori_hesapla` without height and weight) | Same cause as above: the model learned "call early". |
| Plan calories differ from the target and the answer does not say so | 2 of 2 (target 2100 → plan ≈2450, target 2900 → plan ≈2450) | The tool picks the closest stored plan; the answer repeats the meals without the gap. |
| A user value sent wrong or left out | 2 of 11 end-to-end runs (`aktivite: orta` for "haftada 1-2 gün yürüyorum"; `seviye` left out after "yeni başladım") | Few training examples map light activity to `az` and "yeni başladım" to `baslangic`. |

Base Qwen has the opposite problem: it asks for the missing info in 8 of 8 "eksik" scenarios but also when everything is given, so it misses 8 of 11 calls in the scenarios. v3 asks in 6 of 8 and calls early in the other 2. v4 should keep v3's calls on full information.

## Data changes

1. **Missing-info pairs (≈60 new synthetic conversations).** For every tool, the same request twice: once with the required info missing (gold: one short question, then the call after the user answers), once complete (gold: direct call). This puts the decision "ask or call" in the data instead of "always call".
2. **Fix the 14 parallel `kalori_hesapla` + `beslenme_plani_olustur` calls.** Make them sequential: first `kalori_hesapla`, then `beslenme_plani_olustur` with the `gunluk_kalori` from its result.
3. **User values exactly as said.** Add examples for activity words ("haftada 1-2 gün yürüyorum" → `az`, "hiç spor yapmıyorum" → `hareketsiz`) and level words ("yeni başladım" → `baslangic`).
4. **No defaults for `gunler`.** Only fill `gunler` when the user names days. Leave it out otherwise (the tool works without it).
5. **Calorie gap note (needs a tool change, kept for v4).** When `yaklasik_kalori` differs from `hedef_kalori` by more than 10 %, the answer should say it, e.g. "Bu plan yaklaşık 2450 kcal, hedefin 2100; porsiyonları biraz küçült." This needs either a closer plan in the database or a scaling step in the tool. Both change tool output, so they would also break the 217/217 parity between the training tools and the app. They are planned for v4 together with regenerated data, not patched into v3.
6. Keep the rest as it is (277 conversations, same tools), and hold out `data/split_v4.json` (27 conversations, balanced by tool) for validation loss.

## How v4 will be judged

Same scorer (v2.2), same three sets, reported next to v3, never mixed with scorer v1:

- hand-written test set (both tool-result versions), unnecessary calls and invented values first
- the 25 balanced scenarios, per type (`eksik`, `tam`, `opsiyon`, `sonuc`, `metin`), plus the end-to-end check with both results: "tool ran + text answer" (v3: 10/11) and "request met" (v3: 6/11)
- text answers judged by a person with the review sheet (`metin_uygun_%`), and blind side by side (base vs v3 now, v3 vs v4 later, model names hidden: `scripts/blind_review.py`)

v4 is better than v3 only if unnecessary calls and invented values go down, "asks for the missing info" rises above 6/8 and "request met" above 6/11, **and** right tool on the "tam" scenarios stays at 8/8. Before v4, the 79 text turns of v3 should be judged by a person (sheet ready), so v4 can be compared on answer quality too.

## Done before v4 (2026-12-03 evening)

- Nutrition tool: the final menu is checked against every restriction (milk + egg gave curd cheese, vegan + egg too); ASCII spellings like `fistik` are recognised. Training tool calls still give their recorded results (217/217), so v3's data is unchanged.
- Scorer v2.2: the final answer must name something from the tool result, keep calories and grams apart, and not negate the calorie gap.
- The app's system prompt ("FitCoach") gives the same scenario numbers as the training prompt.

## Done for v4 data (2026-12-03 night)

`python3 scripts/build_v4.py` → `data/sentetik_v4.jsonl` (361 conversations; `data/sentetik.jsonl`, the v3 data, is unchanged). Stats: `results/v4_data_stats.json`. Tests: `tests/test_tools.py` (`V4Data`).

- Items 1 and 2: the 14 same-turn `kalori_hesapla` + `beslenme_plani_olustur` conversations are sequential, with `gunluk_kalori` taken from the result. 84 new AI-written conversations (`data/sentetik_src_v4/`): ask first, then call (kalori, plan, program, exercises), calculate → plan in two turns, `gunler` only when the user names days, activity and level words ("haftada 1-2 gün yürüyüş" → `az`, "yeni başladım" → `baslangic`), and text-only answers. Coach questions: 34 → 84; conversations whose first coach turn is a call: 146/277 → 158/361.
- Item 7: when the plan is more than 10 % off the target, the answer says so (15 v3 answers got one sentence; the new ones too).
- Item 8: unknown allergens (susam, kivi, hardal): the answer is the tool's warning, no menu, no numbers.
- Item 5: the app's system prompt (FitCoach).
- Overlap: new conversations vs the hand-written test set max 0.28 and vs the scenarios max 0.40 (character 3-gram Jaccard; five that were closer were rephrased); the whole v4 set has the same maximum as v3 (test 0.376, scenarios 0.692). Every tool call gives its recorded result.

## Still to do before training v4

1. ~~Sequential calls~~ and ~~missing-info conversations~~: done in the data, see above. Training v4 needs the notebook pointed at `data/sentetik_v4.jsonl` (free Colab T4, about the same time as v3).
2. Have a person read the 84 new conversations before training.
3. Fill the blind side-by-side sheet for the 79 text turns.
4. Keep a final Turkish test set that nobody looks at while v4 is built, written by other people in their own words.
5. ~~Train v4 with the app's system prompt~~: the v4 data already uses it.
6. Fewer unnecessary calls: v3 called a tool on 32 of 79 turns that needed none (base: 5/79). Target: no more than base.
7. Calorie gaps: when the stored plan is far from the target (2100 or 2900 asked, 2450 returned), the answer must say the difference. Done in the data (answers say the gap); more plans between the stored ones would still need a tool change.
8. Withheld menus: when the tool returns no menu (unknown allergen), the model wrote one anyway with made-up macros. Done in the data (3 conversations). The app covers this for now (fitkoc-app `grounding.py`).
