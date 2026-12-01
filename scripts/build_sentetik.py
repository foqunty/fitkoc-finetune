#!/usr/bin/env python3
"""
Build the synthetic set: data/sentetik_src/*.txt -> data/sentetik.jsonl

Source format (written by the generator model, see data/sentetik_src/PROMPT.md):
  user: ...                      user message
  koç: ...                       assistant message (consecutive koç lines are joined)
  call: tool_adi {"arg": ...}    tool call; NO tool: line is written by hand
  ---                            end of conversation, '#' lines are comments

Tool results are computed by scripts/fitkoc_tools.py from data/db, so every
result is consistent with the real tools. Placeholders in koç lines / call
args are filled from the latest result of the matching tool:
  {{kcal}} {{protein}} {{karb}} {{yag}}           kalori_hesapla
  {{program}} {{program_not}} {{uyari}}            antrenman_programi_olustur
  {{plan}} {{plan_not}}                            beslenme_plani_olustur
  {{egzersizler}} {{egzersiz_liste}} {{ilk}}       egzersiz_ara

  python3 scripts/build_sentetik.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fitkoc_tools import calistir  # noqa: E402
from txt2jsonl import SYSTEM_PROMPT, report, validate  # noqa: E402

SRC = ROOT / "data" / "sentetik_src"
OUT = ROOT / "data" / "sentetik.jsonl"
REVIEW = ROOT / "data" / "inceleme" / "inceleme_50.txt"
GOLD = ROOT / "data" / "sohbetler.jsonl"
HF = ROOT / "hf_dataset"
TAG_RE = re.compile(r"^(user|koç|call):\s*(.*)$")
CALL_RE = re.compile(r"^([a-z_]+)\s*(\{.*\})\s*$")
PH_RE = re.compile(r"\{\{(\w+)\}\}")
OGUN = {"kahvalti": "Kahvaltı", "kusluk": "Kuşluk", "ogle": "Öğle", "ara_ogun": "Ara öğün", "ikindi": "İkindi",
        "aksam": "Akşam", "kahvalti_ogle": "Geç kahvaltı", "gece": "Yatmadan önce"}


def pretty(s):
    s = re.sub(r"(\d)x(\d)", r"\1×\2", s)
    return re.sub(r"(\d)-(\d)", r"\1–\2", s)


def render(name, res):
    v = {}
    if name == "kalori_hesapla":
        v = {"kcal": res["gunluk_kalori"], "protein": res["protein_g"], "karb": res["karbonhidrat_g"], "yag": res["yag_g"]}
    elif name == "antrenman_programi_olustur":
        lines = [f"{g[0].upper() + g[1:]}: " + " · ".join(pretty(h).split(", ")) for g, h in res["gunler"].items()]
        v = {"program": "\n".join(lines), "program_not": pretty(res.get("not", "")), "uyari": res.get("uyari", "")}
    elif name == "beslenme_plani_olustur":
        v = {"plan": "\n".join(f"{OGUN[k]}: {pretty(x)}" for k, x in res["ogunler"].items()), "plan_not": res["not"]}
    elif name == "egzersiz_ara":
        items = res if isinstance(res, list) else []
        v = {"egzersizler": ", ".join(f"{e['ad']} ({pretty(e['set'])})" for e in items),
             "egzersiz_liste": "\n".join(f"- {e['ad']}: {pretty(e['set'])}" for e in items),
             "ilk": items[0]["ad"] if items else ""}
    return v


def fill(text, vals, where):
    def sub(m):
        k = m.group(1)
        if k not in vals or vals[k] in ("", None):
            raise ValueError(f"{where}: '{{{{{k}}}}}' doldurulamadı")
        return str(vals[k])
    return PH_RE.sub(sub, text)


def build_block(lines, where):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    vals = {}
    pending_calls = []

    def flush_calls():
        nonlocal pending_calls
        if not pending_calls:
            return
        last = msgs[-1]
        content = None
        if last["role"] == "assistant" and "tool_calls" not in last:  # "bakıyorum kanka" + call
            content = msgs.pop()["content"]
        m = {"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in pending_calls]}
        if content:
            m = {"role": "assistant", "content": content, "tool_calls": m["tool_calls"]}
        msgs.append(m)
        for n, _, r in pending_calls:
            msgs.append({"role": "tool", "name": n, "content": json.dumps(r, ensure_ascii=False)})
        pending_calls = []

    for no, tag, body in lines:
        w = f"{where}:{no}"
        if tag == "call":
            m = CALL_RE.match(fill(body, vals, w))
            if not m:
                raise ValueError(f"{w}: call formatı bozuk")
            name, args = m.group(1), json.loads(m.group(2))
            res = calistir(name, args)
            pending_calls.append((name, args, res))
            vals.update(render(name, res))
            continue
        flush_calls()
        text = fill(body, vals, w)
        role = "user" if tag == "user" else "assistant"
        if msgs[-1]["role"] == role and role == "assistant" and "tool_calls" not in msgs[-1]:
            msgs[-1]["content"] += "\n" + text
        elif msgs[-1]["role"] == role == "user":
            msgs[-1]["content"] += "\n" + text
        else:
            msgs.append({"role": role, "content": text})
    flush_calls()
    return msgs


def read_review():
    """Decisions from the manual review file: {id: (karar, not)}."""
    if not REVIEW.exists():
        return {}
    out, cur = {}, None
    for line in REVIEW.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^=+ (\S+) ", line)
        if m:
            cur = m.group(1)
        elif cur and line.startswith("KARAR:"):
            out[cur] = [line[6:].strip().lower(), ""]
        elif cur and line.startswith("HATA:") and cur in out:
            out[cur][1] = line[5:].strip()
    return out


def main():
    tools = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
    tool_index = {t["function"]["name"]: t["function"] for t in tools}
    convs, labels, problems = [], [], {}
    for f in sorted(SRC.glob("*.txt")):
        block, start = [], None
        rows = f.read_text(encoding="utf-8").splitlines() + ["---"]
        for no, raw in enumerate(rows, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line == "---":
                if block:
                    where = f"{f.name}:{start}"
                    labels.append(where)
                    try:
                        msgs = build_block(block, f.name)
                        cid = f"{f.stem.split('_')[0]}-{len([x for x in labels if x.startswith(f.name)]):03d}"
                        conv = {"id": cid, "messages": msgs, "tools": tools, "kaynak": "ai", "kontrol": "-"}
                        errs = validate(conv, tool_index)
                    except Exception as e:  # noqa: BLE001
                        conv, errs = {"messages": []}, [str(e)]
                    convs.append(conv)
                    if errs:
                        problems[len(convs) - 1] = errs
                block, start = [], None
                continue
            m = TAG_RE.match(line)
            if not m:
                if block:  # continuation line
                    n, t, b = block[-1]
                    block[-1] = (n, t, b + "\n" + line)
                    continue
                problems.setdefault(-1, []).append(f"{f.name}:{no}: etiketsiz satır")
                continue
            start = start or no
            block.append((no, m.group(1), m.group(2)))
    if -1 in problems:
        print("\n".join(problems.pop(-1)))
        sys.exit(1)
    ok = report(convs, labels, problems, tool_index)
    if not ok:
        sys.exit(1)

    kararlar = read_review()
    bad = {k: v for k, v in kararlar.items() if v[0] not in ("ok", "duzeltildi", "sil", "")}
    if bad:
        sys.exit(f"Geçersiz KARAR (ok/duzeltildi/sil olmalı): {bad}")
    kept, silinen = [], 0
    for c in convs:
        karar = kararlar.get(c["id"], ["", ""])[0]
        if karar == "sil":
            silinen += 1
            continue
        if karar in ("ok", "duzeltildi"):
            c["kontrol"] = karar
        kept.append(c)
    with OUT.open("w", encoding="utf-8") as fh:
        for c in kept:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n📄 {OUT.relative_to(ROOT)} yazıldı ({len(kept)} satır, incelemede silinen: {silinen}).")

    # Hugging Face splits: synthetic -> train, hand-written gold set -> test
    gold = GOLD.read_text(encoding="utf-8").splitlines()
    (HF / "train.jsonl").write_text(OUT.read_text(encoding="utf-8"), encoding="utf-8")
    (HF / "test.jsonl").write_text("\n".join(gold) + "\n", encoding="utf-8")
    n = len(kept) + len(gold)
    print(f"📦 hf_dataset: train={len(kept)}  test={len(gold)}  (test oranı %{100 * len(gold) / n:.1f})")


if __name__ == "__main__":
    main()
