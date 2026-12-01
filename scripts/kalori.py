#!/usr/bin/env python3
"""
kalori_hesapla tool implementation (Mifflin-St Jeor).

Used to produce consistent tool results in the dataset and later by the
backend in the full stack app.

  python3 scripts/kalori.py erkek 19 178 85 orta koru
"""
import json
import sys

AKTIVITE = {"hareketsiz": 1.2, "az": 1.375, "orta": 1.55, "yuksek": 1.725}
HEDEF = {"kilo_ver": -500, "koru": 0, "kilo_al": 300}
PROTEIN_G_PER_KG = {"kilo_ver": 1.6, "koru": 1.8, "kilo_al": 1.8}
YAG_ORANI = 0.25  # share of calories from fat


def kalori_hesapla(cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef):
    bmr = 10 * kilo_kg + 6.25 * boy_cm - 5 * yas + (5 if cinsiyet == "erkek" else -161)
    kcal = round((bmr * AKTIVITE[aktivite] + HEDEF[hedef]) / 50) * 50  # round to 50
    protein = round(kilo_kg * PROTEIN_G_PER_KG[hedef])
    yag = round(kcal * YAG_ORANI / 9)
    karb = round((kcal - protein * 4 - yag * 9) / 4)
    return {"gunluk_kalori": kcal, "protein_g": protein, "karbonhidrat_g": karb, "yag_g": yag}


if __name__ == "__main__":
    c, y, b, k, a, h = sys.argv[1:7]
    print(json.dumps(kalori_hesapla(c, int(y), float(b), float(k), a, h), ensure_ascii=False))
