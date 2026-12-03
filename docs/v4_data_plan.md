# v4 data plan (not trained yet)

Built from the scorer v2 error distribution of v3 (hand-written test set with recomputed tool results, plus the 25 balanced scenarios). The goal for v4 is **fewer unnecessary calls and fewer invented values, without losing the calls v3 already gets right**.

## What v3 gets wrong

| Finding | Number | Where it comes from |
|---|---|---|
| Unnecessary calls happen where the coach should ask a question | 30 of 32 unnecessary calls are on turns where the hand-written coach asks for missing info | Training data: only 45 of 510 assistant turns are questions, and the first coach answer is a tool call in 146 of 277 conversations. In the test set 43 of 100 turns are questions. |
| Invented `gunler` (days) | 20 calls | The model fills `gunler` with standard days ("pazartesi, çarşamba, cuma") nobody gave. |
| Invented `gunluk_kalori` in `beslenme_plani_olustur` | 15 calls | 14 training conversations call `kalori_hesapla` and `beslenme_plani_olustur` **in the same turn**, so the calorie target of the plan cannot come from the tool result and is guessed. |
| Invented body data in `kalori_hesapla` (`yas`, `boy_cm`, `kilo_kg`) | 8 calls each | "Kilo vermek istiyorum" → a call with a made-up age, height and weight. |
| Calls with a missing required field | 1 of 8 "eksik" scenarios (`kalori_hesapla` without height and weight) | Same cause as above: the model learned "call early". |
| Plan calories differ from the target and the answer does not say so | 2 of 2 (target 2100 → plan ≈2450, target 2900 → plan ≈2450) | The tool picks the closest stored plan; the answer repeats the meals without the gap. |

Base Qwen has the opposite problem: it asks a question in 7 of 8 "eksik" scenarios but also when everything is given, so it misses 8 of 11 calls in the scenarios. v4 should keep v3's calls on full information.

## Data changes

1. **Missing-info pairs (≈60 new synthetic conversations).** For every tool, the same request twice: once with the required info missing (gold: one short question, then the call after the user answers), once complete (gold: direct call). This puts the decision "ask or call" in the data instead of "always call".
2. **Fix the 14 parallel `kalori_hesapla` + `beslenme_plani_olustur` calls.** Make them sequential: first `kalori_hesapla`, then `beslenme_plani_olustur` with the `gunluk_kalori` from its result.
3. **No defaults for `gunler`.** Only fill `gunler` when the user names days. Leave it out otherwise (the tool works without it).
4. **Calorie gap note (needs a tool change, kept for v4).** When `yaklasik_kalori` differs from `hedef_kalori` by more than 10 %, the answer should say it, e.g. "Bu plan yaklaşık 2450 kcal, hedefin 2100; porsiyonları biraz küçült." This needs either a closer plan in the database or a scaling step in the tool. Both change tool output, so they would also break the 217/217 parity between the training tools and the app. They are planned for v4 together with regenerated data, not patched into v3.
5. Keep the rest as it is (277 conversations, same tools), and hold out `data/split_v4.json` (27 conversations, balanced by tool) for validation loss.

## How v4 will be judged

Same scorer v2, same three sets, reported next to v3, never mixed with scorer v1:

- hand-written test set (both tool-result versions), unnecessary calls and invented values first
- the 25 balanced scenarios, per type (`eksik`, `tam`, `opsiyon`, `sonuc`, `metin`), plus the end-to-end check
- text answers judged by a person with the review sheet (`metin_uygun_%`)

v4 is better than v3 only if unnecessary calls and invented values go down **and** right-tool on the "tam" scenarios stays at 8/8.
