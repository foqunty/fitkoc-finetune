# Synthetic data — check report

## Generation
- **Model:** Claude Opus 5.5 (`claude-opus-5-5`), in Claude Code, 02.12.2026
- **Prompt:** [`data/sentetik_src/PROMPT.md`](../sentetik_src/PROMPT.md)
- **Output:** 277 conversations (165 with tool calls = 60%, 46 with 2+ tool calls, 112 tool-free). Tool results are computed by the real tool code (`scripts/fitkoc_tools.py`), not written by the model.

## Scripted checks (all 277 conversations)
`scripts/build_sentetik.py` → `scripts/txt2jsonl.py` validator: valid JSON, tool exists, arguments match the schema (required keys, unknown keys, types, enums, ranges), every call has a result, conversation starts with the user and ends with an assistant answer, no duplicates, no broken Turkish characters, tool-call ratio ≥ 40%.

Result: **0 errors**. During generation the script caught and I fixed: placeholders filled from the wrong tool result when the same tool was called twice in one turn (2 conversations), and coach sentences that did not match the tool result (4 conversations).

## Manual review (50 conversations, read by hand)
50 conversations picked at random with a fixed seed (30 with tool calls, 20 without): [`inceleme_50.txt`](inceleme_50.txt).

| Decision | Count |
|---|---|
| `ok` | 28 |
| `duzeltildi` (fixed) | 22 |
| `sil` (deleted) | 0 |

### Top 3 error types
1. **Unnatural coach reply (`dogal_degil`) — 12.** Mostly off-topic refusals (match score, crypto, homework, weather, recipe) that sounded polite but robotic, not like a casual gym coach. Rewritten in the coach's own voice (e.g. "Ben borsa mıyım kanka :)").
2. **Tool called without asking for missing info (`eksik_bilgi` / `eksik_tool`) — 8 conversations.** The coach did not ask the user's level or goal before calling a tool, or the tool's default picked a level the user never said. Fixed by adding the question to the conversation, and at the tool level:
   - 4-day programs for beginners now return full body instead of upper/lower (same rule as the gold set: beginners start with full body).
   - `egzersiz_ara` with `seviye: ileri` returned beginner exercises; it now returns the requested level first and at most one level below.
3. **Missing practical detail (`diger` / quantities) — 2.** The coach told a first-timer to read the picture on the machine instead of explaining how to use it; meal plans gave portions like "1 large baked potato" without grams. Fixed: machine-use instructions added; grams/ml added to the meal-plan database.

Notes: the reviewer suggested a few coach lines with insults ("salak mısın") and swearing; these were softened to keep the casual tone without teaching the model to insult users.

## Second round (04.12.2026, 10 more conversations)

Read by hand for the shared NEXA dataset ([nexa-lab-ai/nexa-bench](https://github.com/nexa-lab-ai/nexa-bench), `chats/foqunty.jsonl`): 6 `ok`, 4 fixed. Total reviewed there: 60/277 (22%).

| Line in `sentetik.jsonl` | Decision | Fix |
|---|---|---|
| 12 | fixed | coach explains there is no need to fear free weights before giving the machine program |
| 84 | fixed | coach advises against intermittent fasting, suggests a calorie cut instead; plan re-run with the real tool (2000 kcal, 4 meals) |
| 113 | fixed | coach says what the calorie target is based on (age, height, weight, training days, cut), without the formula |
| 166, 197, 205, 230, 247 | ok | |
| 261 | ok | the plan uses lor instead of egg, because the user said no eggs |
| 216 | fixed | coach adds that the best split is the one you enjoy and stick with |

The fixes are in the nexa-bench file only. `data/sentetik.jsonl` here stays as it was, because v1–v4 were trained on it.
