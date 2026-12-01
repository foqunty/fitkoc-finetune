#!/usr/bin/env python3
"""
Pick 50 synthetic conversations for the manual review and write them to
data/inceleme/inceleme_50.txt in a readable form (30 with tool calls,
20 without, fixed seed). Will not overwrite an existing review file.

  python3 scripts/inceleme_hazirla.py
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "sentetik_src"
OUT = ROOT / "data" / "inceleme" / "inceleme_50.txt"

HEADER = """# =====================================================================
#  FitKoç — sentetik veri elle inceleme (50 sohbet)
#
#  Her sohbeti oku ve altındaki iki satırı doldur:
#    KARAR: ok          -> sorun yok
#    KARAR: duzeltildi  -> sorunu düzelttim
#    KARAR: sil         -> kötü, veri setinden çıksın
#    HATA:  <türü> - <kısa açıklama>   (ok ise boş bırak)
#
#  Hata türleri (rapordaki "en sık 3 hata" buradan sayılacak):
#    ton             -> koç fazla resmi / robotik / kanka-kral tutmuyor
#    dogal_degil     -> müşteri gerçek biri gibi yazmıyor
#    bilgi_hatasi    -> spor/beslenme bilgisi yanlış ya da eksik
#    gereksiz_tool   -> tool'a gerek yokken çağırmış
#    eksik_tool      -> tool çağırması gerekirken çağırmamış
#    yanlis_arguman  -> tool'a yanlış değer göndermiş (ör. aktivite yanlış)
#    eksik_bilgi     -> zorunlu bilgiyi sormadan tool çağırmış
#    tutarsiz        -> koçun cevabı tool sonucuyla uyuşmuyor
#    guvenlik        -> doktora yönlendirmesi gerekirken yönlendirmemiş
#    diger
#
#  "duzeltildi" dersen düzeltmeyi kaynak dosyada yap (her sohbetin
#  üstünde hangi dosya ve satır olduğu yazıyor), sonra çalıştır:
#    python3 scripts/build_sentetik.py
#  Kararların otomatik okunur: "sil" olanlar çıkar, diğerlerine etiket yazılır.
# =====================================================================
"""


def source_location(first_user):
    for f in sorted(SRC.glob("*.txt")):
        for no, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip() == f"user: {first_user.splitlines()[0]}":
                return f"data/sentetik_src/{f.name}:{no}"
    return "?"


def render(conv):
    out = []
    for m in conv["messages"][1:]:
        if m["role"] == "user":
            out.append(f"Müşteri: {m['content']}")
        elif m["role"] == "tool":
            txt = m["content"]
            out.append(f"  [TOOL SONUCU] {txt[:300]}{' ...' if len(txt) > 300 else ''}")
        elif m.get("tool_calls"):
            if m.get("content"):
                out.append(f"Koç: {m['content']}")
            for c in m["tool_calls"]:
                fn = c["function"]
                out.append(f"  [TOOL ÇAĞRISI] {fn['name']} {json.dumps(fn['arguments'], ensure_ascii=False)}")
        else:
            out.append(f"Koç: {m['content']}")
    return "\n".join(out)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.relative_to(ROOT)} zaten var, üzerine yazmıyorum.")
    convs = [json.loads(l) for l in (ROOT / "data" / "sentetik.jsonl").read_text(encoding="utf-8").splitlines() if l]
    tool = [c for c in convs if any(m.get("tool_calls") for m in c["messages"])]
    free = [c for c in convs if c not in tool]
    rnd = random.Random(42)
    secim = rnd.sample(tool, 30) + rnd.sample(free, 20)
    rnd.shuffle(secim)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    parts = [HEADER]
    for i, c in enumerate(secim, 1):
        first_user = next(m["content"] for m in c["messages"] if m["role"] == "user")
        parts.append(f"\n========== {c['id']} ({i}/50) — kaynak: {source_location(first_user)}\n")
        parts.append(render(c))
        parts.append("\nKARAR: \nHATA: \n")
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)} yazıldı: 50 sohbet (30 tool'lu, 20 tool'suz).")


if __name__ == "__main__":
    main()
