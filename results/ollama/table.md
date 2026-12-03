## Scorer v2.3 (2026-12-03)

v2.1 = v2 plus: a request without "?" ("boyunu ve kilonu yaz") counts as a follow-up question. v2.2: result carried needs the calories written as calories and the protein as grams ("134 kalori, 2350 g protein" no longer counts). v2.3: an answer that also recommends other calories or protein (more than 10 % off) does not count. Older numbers stay in summary.json (keys *_v2_2, *_v2_1, *_v2). Text answers are not scored automatically (see metin_incelenen). Lenient arguments: a left-out optional field is not an error. Invented: model calls with a value nobody gave. Result carried: answers after kalori_hesapla that repeat its calories and protein.

**hand-written test set, tool results as written**

| model | right tool % | right args % (strict) | right args % (lenient) | missed calls | unnecessary calls | no tool on text turns % | follow-up question % | calls with invented values | result carried % | format errors |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2-3b-base | 4.8 | 0.0 | 4.8 | 8/21 | 40/79 | 48.1 | 29.5 | 24/53 | None (0 turns) | 40 |
| llama3.2-3b-fitkoc | 52.4 | 9.5 | 38.1 | 3/21 | 27/79 | 65.8 | 34.1 | 8/45 | None (0 turns) | 11 |
| qwen3-4b-base | 71.4 | 0.0 | 42.9 | 6/21 | 4/79 | 94.9 | 88.6 | 15/19 | None (0 turns) | 0 |
| qwen3-4b-fitkoc | 57.1 | 28.6 | 42.9 | 4/21 | 32/79 | 59.5 | 25.0 | 19/49 | None (0 turns) | 2 |
| qwen3-4b-fitkoc-v4 | 71.4 | 33.3 | 47.6 | 3/21 | 27/79 | 65.8 | 34.1 | 17/45 | None (0 turns) | 1 |

**same conversations, tool results from the current tool code**

| model | right tool % | right args % (strict) | right args % (lenient) | missed calls | unnecessary calls | no tool on text turns % | follow-up question % | calls with invented values | result carried % | format errors |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2-3b-base | 4.8 | 0.0 | 4.8 | 8/21 | 37/79 | 51.9 | 29.5 | 24/50 | None (0 turns) | 38 |
| llama3.2-3b-fitkoc | 52.4 | 9.5 | 38.1 | 3/21 | 28/79 | 64.6 | 34.1 | 7/46 | None (0 turns) | 11 |
| qwen3-4b-base | 71.4 | 0.0 | 42.9 | 6/21 | 5/79 | 93.7 | 88.6 | 16/20 | None (0 turns) | 0 |
| qwen3-4b-fitkoc | 57.1 | 28.6 | 42.9 | 4/21 | 32/79 | 59.5 | 25.0 | 19/49 | None (0 turns) | 2 |
| qwen3-4b-fitkoc-v4 | 71.4 | 33.3 | 47.6 | 3/21 | 26/79 | 67.1 | 34.1 | 16/44 | None (0 turns) | 1 |

## Scorer v1 (history, as published on 2026-12-03 morning)

v1 did not check schema ranges and counted every text answer without a tool call as correct.

**hand-written test set, tool results as written**

| model | Week 4 bench % | right tool % | right arguments % | unnecessary calls | missed calls | follow-up question % | format errors (tool) |
|---|---|---|---|---|---|---|---|
| llama3.2-3b-base | 58.7 | 4.8 | 0.0 | 40/79 | 8/21 | 23.3 | 40 |
| llama3.2-3b-fitkoc | 51.3 | 52.4 | 9.5 | 27/79 | 3/21 | 27.9 | 11 |
| qwen3-4b-base | 2.0 | 71.4 | 0.0 | 4/79 | 6/21 | 88.4 | 0 |
| qwen3-4b-fitkoc | 15.3 | 57.1 | 28.6 | 32/79 | 4/21 | 23.3 | 2 |

**same conversations, tool results from the current tool code**

| model | Week 4 bench % | right tool % | right arguments % | unnecessary calls | missed calls | follow-up question % | format errors (tool) |
|---|---|---|---|---|---|---|---|
| llama3.2-3b-base | 58.7 | 4.8 | 0.0 | 37/79 | 8/21 | 23.3 | 38 |
| llama3.2-3b-fitkoc | 51.3 | 52.4 | 9.5 | 28/79 | 3/21 | 27.9 | 11 |
| qwen3-4b-base | 2.0 | 71.4 | 0.0 | 5/79 | 6/21 | 86.0 | 0 |
| qwen3-4b-fitkoc | 15.3 | 57.1 | 28.6 | 32/79 | 4/21 | 25.6 | 2 |
