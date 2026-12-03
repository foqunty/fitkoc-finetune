#!/usr/bin/env python3
"""
FitKoç tool implementations, backed by data/db/*.json and scripts/kalori.py.

Used to compute tool results for the synthetic dataset and, later, by the
backend of the full stack app. Standard library only.

  python3 scripts/fitkoc_tools.py antrenman_programi_olustur '{"gun_sayisi": 3}'
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kalori import kalori_hesapla as _kalori  # noqa: E402

DB = Path(__file__).resolve().parent.parent / "data" / "db"
_ANT = json.loads((DB / "antrenman_programlari.json").read_text(encoding="utf-8"))
_BES = json.loads((DB / "beslenme_planlari.json").read_text(encoding="utf-8"))
_EGZ = json.loads((DB / "egzersizler.json").read_text(encoding="utf-8"))["egzersizler"]

SEVIYE_SIRA = {"baslangic": 0, "orta": 1, "ileri": 2}
GUN_TR = {"pazartesi": "pazartesi", "sali": "salı", "carsamba": "çarşamba", "persembe": "perşembe",
          "cuma": "cuma", "cumartesi": "cumartesi", "pazar": "pazar"}
VARSAYILAN_GUNLER = {
    1: ["pazartesi"], 2: ["pazartesi", "perşembe"], 3: ["pazartesi", "çarşamba", "cuma"],
    4: ["pazartesi", "salı", "perşembe", "cuma"], 5: ["pazartesi", "salı", "çarşamba", "cuma", "cumartesi"],
    6: ["pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi"],
    7: ["pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar"],
}
ETIKET = {"ust": "üst vücut", "alt": "alt vücut", "push": "push", "pull": "pull", "legs": "legs",
          "aktif_dinlenme": "aktif dinlenme"}


# ------------------------------------------------------------ egzersiz_ara
def egzersiz_ara(kas_grubu, ekipman=None, seviye=None):
    sonuc = []
    for e in _EGZ:
        if e["kas_grubu"] != kas_grubu:
            continue
        if ekipman and e["ekipman"] != ekipman:
            continue
        if seviye and not 0 <= SEVIYE_SIRA[seviye] - SEVIYE_SIRA[e["seviye"]] <= 1:
            continue  # same level or one below (ileri -> ileri+orta, orta -> orta+baslangic)
        sonuc.append({k: e[k] for k in ("ad", "ekipman", "seviye", "set")})
    if seviye:  # requested level first
        sonuc.sort(key=lambda e: SEVIYE_SIRA[seviye] - SEVIYE_SIRA[e["seviye"]])
    if not sonuc:
        return {"sonuc": [], "mesaj": "Bu filtrelerle hareket bulunamadı. Ekipman veya seviye filtresini kaldırmayı dene."}
    return sonuc[:5]


# ---------------------------------------------- antrenman_programi_olustur
def _ikame(metin, tablo):
    for eski, yeni in tablo.items():
        if eski.startswith("_"):
            continue
        metin = re.sub(rf"(?<![\w]){re.escape(eski)}(?![\w])", yeni, metin)
    return metin


def antrenman_programi_olustur(gun_sayisi, hedef=None, seviye=None, ortam=None,
                               seans_dakika=None, gunler=None, ekipman=None):
    gun_adlari = gunler if gunler and len(gunler) == gun_sayisi else VARSAYILAN_GUNLER[gun_sayisi]
    out = {}
    ev_tipi = None
    if ortam == "ev":
        ev_tipi = ekipman if ekipman in ("yok", "dambil", "lastik") else ("dambil" if ekipman else "yok")
    elif ekipman in ("yok", "dambil", "lastik"):
        ev_tipi = ekipman

    if ev_tipi:
        sablon = _ANT["ev_programlari"][ev_tipi]
        out["program"] = f"{'ev' if ortam == 'ev' else 'salon'}_{ev_tipi}_full_body_{gun_sayisi}"
        out["gunler"] = {g: sablon[i % 3] for i, g in enumerate(gun_adlari)}
    else:
        if gun_sayisi == 1:
            kayit = {"program": "full_body_1", "gunler": {"pazartesi": _ANT["programlar"]["3"]["tum_seviyeler"]["gunler"]["pazartesi"]}}
        else:
            secenek = _ANT["programlar"][str(gun_sayisi)]
            if "tum_seviyeler" in secenek:
                kayit = secenek["tum_seviyeler"]
            else:
                kayit = secenek["orta_ileri" if seviye in ("orta", "ileri") else "baslangic"]
        out["program"] = kayit["program"]
        bloklar = list(kayit["gunler"].items())
        if kayit.get("kalan_gun"):
            bloklar += [("serbest", "Eksik kalan bölgeler ya da hafif full body")] * kayit["kalan_gun"]
        gunluk = {}
        for (anahtar, hareketler), gun in zip(bloklar, gun_adlari):
            parca = anahtar.split("_", 1)
            etiket = ETIKET.get(parca[1]) if len(parca) == 2 else ETIKET.get(anahtar)
            if anahtar == "serbest":
                etiket = "serbest"
            if ekipman in ("makine", "barbell"):
                hareketler = _ikame(hareketler, _ANT["ikameler"][ekipman])
            gunluk[f"{gun} ({etiket})" if etiket else gun] = hareketler
        out["gunler"] = gunluk
        if kayit.get("uyari"):
            out["uyari"] = kayit["uyari"]

    if seans_dakika and seans_dakika <= 40:
        out["gunler"] = {g: ", ".join(h.split(", ")[:3]) for g, h in out["gunler"].items()}
        out["seans_notu"] = f"{seans_dakika} dakikalık seans için her güne 3 ana hareket kondu."
    if hedef:
        out["not"] = _ANT["hedef_notlari"][hedef]
    if seviye == "ileri" and not ev_tipi and gun_sayisi != 5:
        out["seviye_notu"] = "İleri seviye: ana hareketlerde set sayısını 4'e çıkarabilirsin."
    return out


# ------------------------------------------------------------ kalori_hesapla
def kalori_hesapla(cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef):
    return _kalori(cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef)


# ---------------------------------------------------- beslenme_plani_olustur
def _degistir(metin, tablo):
    if not tablo:
        return metin
    anahtarlar = sorted(tablo, key=len, reverse=True)
    desen = re.compile("|".join(re.escape(a) for a in anahtarlar))
    return desen.sub(lambda m: tablo[m.group(0)], metin)


# Every restriction as words that must not be left in the final menu. A substitution can bring in a
# food that breaks another restriction (egg -> curd cheese with a milk allergy, vegan + egg), so the
# finished menu is checked against all of them; a conflict gets a safe fallback or a clear warning.
_IZINLI = ["soya sütü", "bitkisel yoğurt", "badem sütü", "yulaf sütü", "mercimek köftesi"]  # not milk / not meat
_SUT = r"\b(süt|peynir|yoğurt|kefir|lor|ayran|tereyağ|krema)"
_YASAK = {
    "süt": _SUT,
    "laktoz": _SUT,
    "yumurta": r"\b(yumurta|omlet)",
    "gluten": r"\b(ekmek|bulgur|galeta|makarna|buğday)",
    "balık": r"\b(balık|somon|ton balığı)",
    "kuruyemiş": r"\b(badem|fındık|ceviz|fıstık|kaju)",
    "vejetaryen": r"\b(tavuk|balık|hindi|köfte|kıyma|et)\b",
    "soya": r"\b(soya|tofu|edamame)",
}
_YASAK["vegan"] = "|".join([_YASAK["vejetaryen"], _SUT, _YASAK["yumurta"], r"\bbal\b"])
_ON_EKLER = {"laktoz": r"laktozsuz \w+", "gluten": r"glutensiz \w+"}
_YEDEK = {  # safe replacement when the first substitution breaks another restriction
    "bol lorlu sebze kavurma": ["tofulu sebze kavurma (200 g tofu)", "nohutlu sebze kavurma (1 büyük kâse nohut)"],
    "lorlu sebze kavurma": ["tofulu sebze kavurma (150 g tofu)", "nohutlu sebze kavurma (1 kâse nohut)"],
    "150 g mercimek köftesi veya 2 yumurtalı omlet": "150 g mercimek köftesi",
    "laktozsuz yoğurt": "bitkisel yoğurt",
    "laktozsuz kefir": ["soya sütü", "yulaf sütü"],
    "laktozsuz peynir": "2 yemek kaşığı humus",
    "tofulu menemen (150 g tofu)": "nohutlu sebze kavurma (1 kâse nohut)",
    "tofulu menemen (200 g tofu)": "nohutlu sebze kavurma (1 büyük kâse nohut)",
    "tofulu sebze kavurma (150 g tofu)": "nohutlu sebze kavurma (1 kâse nohut)",
    "tofulu sebze kavurma (200 g tofu)": "nohutlu sebze kavurma (1 büyük kâse nohut)",
    "150 g mercimek köftesi veya 150 g tofu": "150 g mercimek köftesi",
    "soya sütü": "yulaf sütü",
}
BILINEN_KISITLAR = sorted(k for k in _YASAK if k not in ("vejetaryen", "vegan"))


def kisit_ihlalleri(metin, kisitlar):
    """[(restriction, word)] for every word in the text that a restriction forbids."""
    out = []
    for k in kisitlar:
        if k not in _YASAK:
            continue
        t = metin.lower()
        if k != "soya":
            for izinli in _IZINLI:
                t = t.replace(izinli, " ")
        if k in _ON_EKLER and k not in ("süt", "vegan"):
            t = re.sub(_ON_EKLER[k], " ", t)
        out += [(k, m.group(0)) for m in re.finditer(_YASAK[k], t)]
    return out


def _kisitlari_uygula(ogunler, kisitlar):
    """Fallbacks where a meal still breaks a restriction, then a warning for anything left."""
    if not kisitlar:
        return ogunler, []
    yeni = {}
    for ad, icerik in ogunler.items():
        if kisit_ihlalleri(icerik, kisitlar):
            for eski, adaylar in sorted(_YEDEK.items(), key=lambda kv: -len(kv[0])):
                if eski not in icerik:
                    continue
                guvenli = next((a for a in ([adaylar] if isinstance(adaylar, str) else adaylar)
                                if not kisit_ihlalleri(a, kisitlar)), None)
                if guvenli:
                    icerik = icerik.replace(eski, guvenli)
        yeni[ad] = icerik
    kalan = [f"{ad}: {w} ({k})" for ad, icerik in yeni.items() for k, w in kisit_ihlalleri(icerik, kisitlar)]
    return yeni, kalan


def beslenme_plani_olustur(gunluk_kalori, ogun_sayisi=4, diyet_tipi="normal", haric_tut=None):
    plan = next(p for p in _BES["planlar"] if p["kalori_araligi"][0] <= gunluk_kalori <= p["kalori_araligi"][1])
    if ogun_sayisi == 2:
        o = plan["ogunler"]["3"]
        ogunler = {"kahvalti_ogle": o["kahvalti"] + "; " + o["ogle"], "aksam": o["aksam"]}
    elif ogun_sayisi == 6:
        ogunler = dict(plan["ogunler"]["5"])
        ogunler["gece"] = "yarım kâse yoğurt (100 g)" if plan["id"] == "kilo_ver" else "1 kâse yoğurt (200 g)"
    else:
        ogunler = dict(plan["ogunler"][str(ogun_sayisi)])

    tablo, uygulanan, taninmayan = {}, [], []
    if diyet_tipi and diyet_tipi != "normal":
        tablo.update(_BES["diyet_tipi_degisimleri"][diyet_tipi])
        uygulanan.append(diyet_tipi)
    for h in haric_tut or []:
        k = h.strip().lower()
        k = _BES["esanlamlilar"].get(k, k)
        if (k in _BES["degisimler"] and not k.startswith("_")) or k in _YASAK:
            tablo.update(_BES["degisimler"].get(k, {}))
            uygulanan.append(k)
        else:
            taninmayan.append(h)
    ogunler = {ad: _degistir(icerik, tablo) for ad, icerik in ogunler.items()}
    ogunler, kalan = _kisitlari_uygula(ogunler, uygulanan)

    not_ = plan["not"]
    if tablo and "kefir" in not_:  # the note mentions kefir; keep only the first sentence
        not_ = not_.split(". ")[0] + "."
    out = {"plan": plan["id"], "hedef_kalori": gunluk_kalori, "yaklasik_kalori": plan["yaklasik_kalori"],
           "ogunler": ogunler, "not": not_}
    if uygulanan:
        out["uygulanan_degisimler"] = uygulanan
    if taninmayan:
        out["uyari"] = "Şunlar için hazır değişim yok, planda geçiyorsa çıkar: " + ", ".join(taninmayan)
    if taninmayan or kalan:  # never hand out a menu that may contain what the user cannot eat
        out.pop("ogunler")
        out["kisitlara_uygun"] = False
        neden = []
        if taninmayan:
            neden.append(", ".join(taninmayan) + " için doğrulanmış bir değişimim yok")
        if kalan:
            neden.append("kısıtlarına uymayan malzeme kaldı (" + "; ".join(kalan) + ")")
        out["uyari"] = ("Menü vermiyorum: " + " ve ".join(neden) + ". Tanıdığım kısıtlar: "
                        + ", ".join(BILINEN_KISITLAR) + ". Başka bir alerjin varsa bir diyetisyene danış.")
    return out


TOOLS = {
    "egzersiz_ara": egzersiz_ara,
    "antrenman_programi_olustur": antrenman_programi_olustur,
    "kalori_hesapla": kalori_hesapla,
    "beslenme_plani_olustur": beslenme_plani_olustur,
}


def calistir(ad, argumanlar):
    return TOOLS[ad](**argumanlar)


if __name__ == "__main__":
    print(json.dumps(calistir(sys.argv[1], json.loads(sys.argv[2])), ensure_ascii=False, indent=2))
