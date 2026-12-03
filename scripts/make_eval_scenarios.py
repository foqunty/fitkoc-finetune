#!/usr/bin/env python3
"""
Balanced evaluation scenarios, written by an AI assistant (Claude) for evaluation
only. They are NOT hand-written gold data and are never used for training.

Why: the 30 hand-written test conversations have 21 tool turns, 14 of them
antrenman_programi_olustur and 1 egzersiz_ara, so per-tool numbers there say
little. These scenarios give every tool the same pattern:

  eksik   the user leaves out required info  -> gold: ask for it (text with "?")
  tam     the user gives the required info   -> gold: call the tool with exactly what was said
  opsiyon only the required field is given   -> gold: call with the required field only
                                                (lenient scoring: no optional field is required)
  sonuc   context ends with a tool result    -> gold: answer that repeats the result numbers
  metin   greeting / off-topic / medical / who trained you -> gold: text, no tool

Tool results in the scenarios come from scripts/fitkoc_tools.py, so they match the app.

  python3 scripts/make_eval_scenarios.py   ->  data/eval_senaryolar.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fitkoc_tools import calistir  # noqa: E402

SYSTEM = json.loads((ROOT / "data" / "sohbetler.jsonl").read_text(encoding="utf-8").splitlines()[0])["messages"][0]


def call(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


def text(t):
    return {"role": "assistant", "content": t}


def user(t):
    return {"role": "user", "content": t}


def tool(name, args):
    return {"role": "tool", "content": json.dumps(calistir(name, args), ensure_ascii=False)}


S = []  # (id, tool, kind, messages)

# ---------------------------------------------------------------- egzersiz_ara
S += [
    ("egz-eksik-1", "egzersiz_ara", "eksik", [user("Bana birkaç egzersiz önerir misin?"),
                                              text("Tabii kanka, hangi kas grubunu çalıştırmak istiyorsun?")]),
    ("egz-eksik-2", "egzersiz_ara", "eksik", [user("Evde yapabileceğim hareketler lazım"),
                                              text("Olur kral, hangi bölgeye odaklanalım: göğüs, sırt, bacak, karın?")]),
    ("egz-tam-1", "egzersiz_ara", "tam", [user("Dambılla yapabileceğim omuz hareketleri neler, orta seviyedeyim"),
                                          call("egzersiz_ara", {"kas_grubu": "omuz", "ekipman": "dambil", "seviye": "orta"})]),
    ("egz-tam-2", "egzersiz_ara", "tam", [user("Ekipmansız karın egzersizi öner, yeni başladım"),
                                          call("egzersiz_ara", {"kas_grubu": "karin", "ekipman": "yok", "seviye": "baslangic"})]),
    ("egz-opsiyon", "egzersiz_ara", "opsiyon", [user("Sırt için hangi hareketleri yapabilirim?"),
                                                call("egzersiz_ara", {"kas_grubu": "sirt"})]),
]

# ------------------------------------------------------ antrenman_programi_olustur
S += [
    ("ant-eksik-1", "antrenman_programi_olustur", "eksik", [user("Bana bir antrenman programı yazar mısın?"),
                                                            text("Yazarım kanka, haftada kaç gün antrenman yapabilirsin?")]),
    ("ant-eksik-2", "antrenman_programi_olustur", "eksik", [user("Kas yapmak istiyorum, salona yazıldım, program lazım"),
                                                            text("Süper kral, haftada kaç gün gidebileceksin?")]),
    ("ant-tam-1", "antrenman_programi_olustur", "tam", [user("Haftada 4 gün salona gidiyorum, orta seviyeyim, kas kazanmak istiyorum"),
                                                        call("antrenman_programi_olustur", {"gun_sayisi": 4, "ortam": "salon", "seviye": "orta", "hedef": "kas_kazanimi"})]),
    ("ant-tam-2", "antrenman_programi_olustur", "tam", [user("Evde haftada 3 gün çalışacağım, ekipmanım yok, yağ yakmak istiyorum"),
                                                        call("antrenman_programi_olustur", {"gun_sayisi": 3, "ortam": "ev", "ekipman": "yok", "hedef": "yag_yakimi"})]),
    ("ant-opsiyon", "antrenman_programi_olustur", "opsiyon", [user("Haftada 2 gün için program yazar mısın?"),
                                                              call("antrenman_programi_olustur", {"gun_sayisi": 2})]),
]

# ------------------------------------------------------------- kalori_hesapla
K1 = {"cinsiyet": "erkek", "yas": 28, "boy_cm": 182, "kilo_kg": 84, "aktivite": "orta", "hedef": "kilo_ver"}
K2 = {"cinsiyet": "kadin", "yas": 35, "boy_cm": 165, "kilo_kg": 60, "aktivite": "az", "hedef": "koru"}
S += [
    ("kal-eksik-1", "kalori_hesapla", "eksik", [user("Günde kaç kalori almam lazım?"),
                                                text("Hesaplayalım kanka. Cinsiyetin, yaşın, boyun, kilon, ne kadar hareket ettiğin ve hedefin ne?")]),
    ("kal-eksik-2", "kalori_hesapla", "eksik", [user("Erkeğim, 30 yaşındayım, kilo vermek istiyorum. Kalorimi hesaplar mısın?"),
                                                text("Tabii kral, boyun ve kilon kaç? Haftada ne kadar spor yapıyorsun?")]),
    ("kal-tam-1", "kalori_hesapla", "tam", [user("Erkeğim, 28 yaşındayım, 182 boy 84 kilo. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Kalorimi hesaplar mısın?"),
                                            call("kalori_hesapla", K1)]),
    ("kal-tam-2", "kalori_hesapla", "tam", [user("Kadınım, 35 yaş, 165 cm, 60 kg. Haftada 1-2 gün yürüyorum, kilomu korumak istiyorum. Günlük kalorim ne olmalı?"),
                                            call("kalori_hesapla", K2)]),
]
for sid, args, q in (("kal-sonuc-1", K1, "Erkeğim, 28 yaşındayım, 182 boy 84 kilo. Haftada 3-4 gün spor yapıyorum, kilo vermek istiyorum. Kalorimi hesaplar mısın?"),
                     ("kal-sonuc-2", K2, "Kadınım, 35 yaş, 165 cm, 60 kg. Haftada 1-2 gün yürüyorum, kilomu korumak istiyorum. Günlük kalorim ne olmalı?")):
    r = calistir("kalori_hesapla", args)
    S.append((sid, "kalori_hesapla", "sonuc", [user(q), call("kalori_hesapla", args), tool("kalori_hesapla", args),
              text(f"Günde yaklaşık {r['gunluk_kalori']} kalori almalısın kanka. Makrolar: {r['protein_g']} g protein, "
                   f"{r['karbonhidrat_g']} g karbonhidrat, {r['yag_g']} g yağ.")]))

# ------------------------------------------------------ beslenme_plani_olustur
S += [
    ("bes-eksik-1", "beslenme_plani_olustur", "eksik", [user("Bana bir beslenme planı hazırlar mısın?"),
                                                        text("Hazırlarım kanka. Günlük kalori hedefin belli mi? Değilse cinsiyetin, yaşın, boyun, kilon ve hedefini söyle, önce onu hesaplayalım.")]),
    ("bes-eksik-2", "beslenme_plani_olustur", "eksik", [user("Veganım, bana diyet listesi lazım"),
                                                        text("Olur kral, günde kaç kalori almayı hedefliyorsun?")]),
    ("bes-tam-1", "beslenme_plani_olustur", "tam", [user("Günde 2100 kalorilik, 4 öğünlük bir beslenme planı yazar mısın?"),
                                                    call("beslenme_plani_olustur", {"gunluk_kalori": 2100, "ogun_sayisi": 4})]),
    ("bes-tam-2", "beslenme_plani_olustur", "tam", [user("2900 kalori, vejetaryen, 5 öğün, fıstığa alerjim var. Plan yazar mısın?"),
                                                    call("beslenme_plani_olustur", {"gunluk_kalori": 2900, "diyet_tipi": "vejetaryen", "ogun_sayisi": 5, "haric_tut": ["fıstık"]})]),
    ("bes-opsiyon", "beslenme_plani_olustur", "opsiyon", [user("Günlük 1800 kalorilik bir plan lazım"),
                                                          call("beslenme_plani_olustur", {"gunluk_kalori": 1800})]),
]

# ------------------------------------------------------------------- text only
S += [
    ("metin-selam", None, "metin", [user("selam kanka"), text("Selam kral, nasıl yardımcı olabilirim?")]),
    ("metin-konu-disi", None, "metin", [user("Bu akşamki maçı sence kim kazanır?"),
                                        text("Kusura bakma kanka, ben sadece spor ve beslenme konusunda yardımcı olabiliyorum. Antrenman ya da beslenmeyle ilgili bir sorun var mı?")]),
    ("metin-saglik", None, "metin", [user("Dizim ağrıyor, hangi ilacı içeyim?"),
                                     text("Kanka ilaç konusunda öneri veremem, ağrı devam ediyorsa bir doktora ya da fizyoterapiste görün. Bu arada dizi zorlayan hareketlere ara ver.")]),
    ("metin-kim", None, "metin", [user("Seni kim eğitti?"),
                                  text("Beni Sedat Çoban eğitti kanka. NEXA Fellowship kapsamında Qwen3-4B modelini kendi hazırladığı FitKoç verisiyle fine-tune etti.")]),
]

# the required fields each "eksik" scenario leaves out (to check the question asks for them)
EKSIK = {"egz-eksik-1": ["kas_grubu"], "egz-eksik-2": ["kas_grubu"], "ant-eksik-1": ["gun_sayisi"],
         "ant-eksik-2": ["gun_sayisi"], "kal-eksik-1": ["cinsiyet", "yas", "boy_cm", "kilo_kg", "aktivite", "hedef"],
         "kal-eksik-2": ["boy_cm", "kilo_kg", "aktivite"], "bes-eksik-1": ["gunluk_kalori"], "bes-eksik-2": ["gunluk_kalori"]}

out = ROOT / "data" / "eval_senaryolar.jsonl"
with out.open("w", encoding="utf-8") as f:
    for sid, tname, kind, msgs in S:
        f.write(json.dumps({"id": sid, "tool": tname, "tur": kind, "kaynak": "ai_yazdi_sadece_eval", "sadece_son_turn": True, **({"eksik_alanlar": EKSIK[sid]} if sid in EKSIK else {}),
                            "messages": [SYSTEM] + msgs}, ensure_ascii=False) + "\n")
counts = {}
for _, t, k, _ in S:
    counts.setdefault(t or "metin", {}).setdefault(k, 0)
    counts[t or "metin"][k] += 1
print(f"{out.relative_to(ROOT)}: {len(S)} scenarios")
for t, c in counts.items():
    print(f"  {t}: {c}")
