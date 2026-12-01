# FitKoç — Fine-tuning a Turkish Fitness & Nutrition Assistant

FitKoç is a Turkish-speaking gym coach assistant. It writes weekly workout programs, suggests exercises, calculates daily calorie needs and builds meal plans — using **tool calls** instead of guessing. It talks casually ("kanka", "kral"), asks for missing information before acting, refuses off-topic questions politely, and sends users to a doctor for injuries.

This repository holds the **NEXA Fellowship Week 5** pipeline:

**data → fine-tune → evaluation → product**

| Step | Status |
|---|---|
| 1. Hand-written gold set (30 conversations) | ✅ done |
| 2. Synthetic set (250+ conversations) + manual & scripted checks | ⏳ in progress |
| 3. Fine-tune 2–3 small models (Unsloth + Colab, QLoRA) | ⏳ |
| 4. Base vs fine-tuned evaluation (Week 4 benchmark + tool-call accuracy) | ⏳ |
| 5. Full stack app running the fine-tuned model | ⏳ |

## Tools

The assistant can call four tools (JSON schemas in [`data/tools.json`](data/tools.json)):

| Tool | What it does | Required args |
|---|---|---|
| `egzersiz_ara` | Search exercises by muscle group, equipment and level | `kas_grubu` |
| `antrenman_programi_olustur` | Build a weekly program from day count (+ goal, level, home/gym, equipment, days) | `gun_sayisi` |
| `kalori_hesapla` | Daily calories + macros (Mifflin–St Jeor × activity factor ± goal) | `cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef` |
| `beslenme_plani_olustur` | Daily meal plan by calorie target, meal count, diet type and exclusions | `gunluk_kalori` |

The tools are backed by real data, which the full stack app will query:

- [`data/db/antrenman_programlari.json`](data/db/antrenman_programlari.json) — 2–7 day programs (full body, upper/lower, push/pull/legs)
- [`data/db/beslenme_planlari.json`](data/db/beslenme_planlari.json) — weight-loss / maintenance / weight-gain plans for 2–6 meals, with substitutions for dairy, gluten, eggs, nuts, vegetarian and vegan diets
- [`scripts/kalori.py`](scripts/kalori.py) — calorie calculator (Mifflin–St Jeor; activity factors 1.2 / 1.375 / 1.55 / 1.725; −500 / 0 / +300 kcal by goal)

## Dataset

[`data/sohbetler.jsonl`](data/sohbetler.jsonl) — one conversation per line, in the OpenAI-style tool-calling format:

```json
{"messages": [
   {"role": "system", "content": "Sen FitKoç adında ..."},
   {"role": "user", "content": "Kral evde iki dambılım var ..."},
   {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 2, "ortam": "ev", "ekipman": "dambil"}}}]},
   {"role": "tool", "name": "antrenman_programi_olustur", "content": "{...}"},
   {"role": "assistant", "content": "Salı günü dambılı göğsünde tutup ..."}],
 "tools": [...], "kaynak": "insan", "kontrol": "-"}
```

- `kaynak`: `insan` (hand-written) or `ai` (synthetic)
- `kontrol`: manual review label for synthetic data — `ok` / `duzeltildi` / `-`

### Gold set (hand-written, no AI)

30 conversations written by hand, covering:

- program requests for 2, 3, 4, 5 and 6 days; gym and home; machines only, dumbbells, bodyweight
- schedule constraints (fixed days, shift workers, A/B days, changing their mind about day count)
- calorie calculation and meal plans for weight loss and maintenance
- vegan, vegetarian, dairy allergy and celiac users
- tool-free turns: greetings, thanks, off-topic questions, injury questions (→ doctor), motivation, follow-up questions

| Metric | Value |
|---|---|
| Conversations | 30 |
| With tool calls | 17 (57%) |
| Multi-tool conversations | 3 |
| Tool-free | 13 |

The gold set goes into the **test split**, so models are evaluated on human-written conversations only.

## Writing & validating conversations

Conversations are written as plain text ([`data/sohbetler.txt`](data/sohbetler.txt)) and converted to JSONL:

```
Müşteri: Kral bende dambıl falan yok. Evde salı pazar yapabileceğim bi program çıkar mı?
Koç: Çıkar kanka. Şınavı yerde rahat yapabiliyor musun?
...
call: antrenman_programi_olustur {"gun_sayisi": 2, "gunler": ["salı", "pazar"], "ortam": "ev", "ekipman": "yok"}
tool: {"salı": [...], "pazar": [...]}
Koç: Kral salı günü 10'ar squattan üç setle başlıyorsun ...
---
```

```bash
# convert + validate
python3 scripts/txt2jsonl.py data/sohbetler.txt --out data/sohbetler.jsonl

# validate an existing JSONL file (e.g. synthetic data)
python3 scripts/txt2jsonl.py --check data/sentetik.jsonl

# calorie calculator
python3 scripts/kalori.py erkek 19 178 85 orta koru
```

The validator checks: valid JSON, tool exists, arguments match the schema (required keys, unknown keys, types, enums, ranges), every call has a result, the conversation ends with an assistant answer, duplicate conversations, broken Turkish characters (mojibake), and reports the tool-call ratio (must be ≥ 40%). Python standard library only.

`templates/` contains the writing guide and an empty skeleton used while writing the gold set (the three examples in `KALIP_sohbetler.txt` are illustrations and are **not** part of the dataset).

## Links

- Hugging Face dataset (gated, auto-approved): [foqunty/fitkoc-tool-calling-tr](https://huggingface.co/datasets/foqunty/fitkoc-tool-calling-tr)
- Fine-tuned models: _coming soon_
- Demo: _coming soon_
