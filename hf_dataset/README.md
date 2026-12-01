---
language:
- tr
license: mit
pretty_name: FitKoç — Turkish Fitness & Nutrition Tool-Calling Conversations
task_categories:
- text-generation
tags:
- tool-calling
- function-calling
- conversational
- fitness
- nutrition
- turkish
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test.jsonl
---

# FitKoç — Turkish Fitness & Nutrition Tool-Calling Conversations

Conversations between users and **FitKoç**, a casual Turkish gym coach assistant that builds workout programs, suggests exercises, calculates calories and writes meal plans by **calling tools**.

Built for the NEXA Fellowship Week 5 (data → fine-tune → evaluation → product). Code, tool data and validator: [github.com/foqunty/fitkoc-finetune](https://github.com/foqunty/fitkoc-finetune).

## Current version

| Split | Source | Conversations |
|---|---|---|
| `test` | hand-written gold set (`kaynak: insan`), no AI | 30 |
| `train` | synthetic (`kaynak: ai`), generated from the gold set and reviewed | coming soon |

The test split contains **only human-written conversations**, so fine-tuned models are evaluated on data they were not generated from. Access is gated to keep the test set out of other models' training data.

Gold set statistics: 17/30 conversations (57%) contain tool calls, 3 use two tools in a row, 13 are tool-free (greetings, thanks, off-topic, injury → doctor, follow-ups).

## Format

One conversation per line (OpenAI-style tool calling):

```json
{"messages": [
   {"role": "system", "content": "Sen FitKoç adında bir spor salonu ve beslenme asistanısın. ..."},
   {"role": "user", "content": "Kral evde iki dambılım var, ikisi de 7,5 kilo. ..."},
   {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 2, "gunler": ["salı", "cuma"], "ortam": "ev", "ekipman": "dambil"}}}]},
   {"role": "tool", "name": "antrenman_programi_olustur", "content": "{\"salı\": [...], \"cuma\": [...]}"},
   {"role": "assistant", "content": "Salı günü dambılı göğsünde tutup 3×10 squat yapıyorsun. ..."}],
 "tools": [...4 tool schemas...],
 "kaynak": "insan",
 "kontrol": "-"}
```

- `kaynak`: `insan` (hand-written) or `ai` (synthetic)
- `kontrol`: manual review label for synthetic rows — `ok`, `duzeltildi` or `-`

## Tools

Schemas in [`tools.json`](tools.json).

| Tool | Purpose | Required |
|---|---|---|
| `egzersiz_ara` | exercises by muscle group / equipment / level | `kas_grubu` |
| `antrenman_programi_olustur` | weekly program by day count (+ goal, level, home/gym, equipment, days) | `gun_sayisi` |
| `kalori_hesapla` | calories + macros (Mifflin–St Jeor × activity factor ± goal) | `cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef` |
| `beslenme_plani_olustur` | daily meal plan by calories, meal count, diet type, exclusions | `gunluk_kalori` |

## Coverage

Program requests for 2–6 days (gym, home, machines only, dumbbells, bodyweight), schedule constraints (fixed days, shift work, A/B days, users changing their mind), calorie and meal planning for weight loss and maintenance, vegan / vegetarian / dairy-allergy / celiac users, and tool-free turns.

## Limitations

- Small (30 conversations); synthetic training data is being added.
- Tool results are realistic mock outputs, not live API responses.
- Not medical advice: the assistant is trained to refer injury and medication questions to a doctor.
- No personal data; all users are fictional.
