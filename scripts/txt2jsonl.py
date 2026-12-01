#!/usr/bin/env python3
"""
FitKoç dataset tool.

  Convert plain-text conversations to JSONL (and validate):
    python3 scripts/txt2jsonl.py data/sohbetler.txt --out data/sohbetler.jsonl

  Validate an existing JSONL file (e.g. synthetic data):
    python3 scripts/txt2jsonl.py --check data/sentetik.jsonl

Checks: valid JSON, tool exists, arguments match the schema (required,
unknown keys, types, enums, ranges), every call has a tool result, the
conversation ends with an assistant answer, duplicates, broken Turkish
characters. Prints dataset stats (tool-call ratio must be >= 40%).
Standard library only.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOOLS = ROOT / "data" / "tools.json"

SYSTEM_PROMPT = (
    "Sen FitKoç adında bir spor salonu ve beslenme asistanısın. Kullanıcılara "
    "antrenman programı, egzersiz seçimi, kalori ihtiyacı ve beslenme planı "
    "konusunda Türkçe, kısa ve anlaşılır cevap verirsin. Samimi konuşursun, "
    "kullanıcıya 'sen' diye ve 'kanka', 'kral' gibi hitaplarla seslenirsin. Gerekli bilgi eksikse "
    "önce kullanıcıya sorarsın. Tıbbi teşhis, ilaç veya sakatlık tedavisi önermez, "
    "kullanıcıyı doktora ya da fizyoterapiste yönlendirirsin. Spor ve beslenme "
    "dışındaki konuları kibarca reddedersin."
)

PREFIX_RE = re.compile(
    r"^\s*(?P<tag>user|kullanici|müşteri|musteri|koç|koc|assistant\s*(?:→|->)\s*tool_call|assistant|asistan|call|tool\s*(?:→|->)|tool)\s*:?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
CALL_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<args>\{.*\})\s*$")
MOJIBAKE_RE = re.compile(r"Ã[\x80-\xbf§¶¼±]|Ä[±°\x9f]|Å[\x9f\x9e]|�")


# ---------------------------------------------------------------- parsing
def normalize_tag(tag):
    t = re.sub(r"\s+", "", tag.lower())
    if t in ("user", "kullanici", "müşteri", "musteri"):
        return "user"
    if "tool_call" in t or t == "call":
        return "call"
    if t.startswith("tool"):
        return "tool"
    return "assistant"


def parse_txt(text):
    """Return list of (start_line, [ (line_no, tag, content) ])."""
    blocks, cur, start = [], [], None
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.strip() == "---":
            if cur:
                blocks.append((start, cur))
            cur, start = [], None
            continue
        m = PREFIX_RE.match(line)
        if not m:
            if cur:  # continuation of previous line
                ln, tag, content = cur[-1]
                cur[-1] = (ln, tag, content + "\n" + line.strip())
                continue
            cur.append((no, "?", line))
            continue
        if start is None:
            start = no
        cur.append((no, normalize_tag(m.group("tag")), m.group("rest").strip()))
    if cur:
        blocks.append((start, cur))
    return blocks


def block_to_conv(lines, tools, kaynak):
    """Build one conversation dict. Returns (conv, errors)."""
    errors, msgs = [], [{"role": "system", "content": SYSTEM_PROMPT}]
    pending = []  # tool names waiting for results
    for no, tag, content in lines:
        if tag == "?":
            errors.append(f"satır {no}: etiket yok (user:/assistant:/call:/tool: ile başlamalı)")
            continue
        if not content:
            errors.append(f"satır {no}: '{tag}:' satırı boş")
            continue
        if "<<" in content or ">>" in content:
            errors.append(f"satır {no}: doldurulmamış <<...>> yeri var")
            continue
        if tag == "user":
            msgs.append({"role": "user", "content": content})
        elif tag == "assistant":
            msgs.append({"role": "assistant", "content": content})
        elif tag == "call":
            m = CALL_RE.match(content)
            if not m:
                errors.append(f"satır {no}: call formatı 'tool_adi {{...}}' olmalı")
                continue
            try:
                args = json.loads(m.group("args"))
            except json.JSONDecodeError as e:
                errors.append(f"satır {no}: argüman JSON'u bozuk ({e.msg})")
                continue
            call = {"type": "function", "function": {"name": m.group("name"), "arguments": args}}
            last = msgs[-1]
            if last["role"] == "assistant" and "tool_calls" in last:
                last["tool_calls"].append(call)
            else:
                msgs.append({"role": "assistant", "tool_calls": [call]})
            pending.append(m.group("name"))
        elif tag == "tool":
            if not pending:
                errors.append(f"satır {no}: önünde call: olmayan tool: satırı")
                continue
            msgs.append({"role": "tool", "name": pending.pop(0), "content": content})
    conv = {"messages": msgs, "tools": tools, "kaynak": kaynak, "kontrol": "-"}
    return conv, errors


# ------------------------------------------------------------- validation
def check_value(val, schema, path):
    t = schema.get("type")
    if t == "string" and not isinstance(val, str):
        return [f"{path} metin olmalı"]
    if t == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
        return [f"{path} tam sayı olmalı"]
    if t == "number" and (not isinstance(val, (int, float)) or isinstance(val, bool)):
        return [f"{path} sayı olmalı"]
    if t == "array":
        if not isinstance(val, list):
            return [f"{path} liste olmalı, ör. [\"süt\"]"]
        errs = []
        for i, item in enumerate(val):
            errs += check_value(item, schema.get("items", {}), f"{path}[{i}]")
        return errs
    errs = []
    if "enum" in schema and val not in schema["enum"]:
        errs.append(f"{path}='{val}' geçersiz; olabilecekler: {'|'.join(schema['enum'])}")
    if "minimum" in schema and isinstance(val, (int, float)) and val < schema["minimum"]:
        errs.append(f"{path}={val} en az {schema['minimum']} olmalı")
    if "maximum" in schema and isinstance(val, (int, float)) and val > schema["maximum"]:
        errs.append(f"{path}={val} en fazla {schema['maximum']} olmalı")
    return errs


def validate(conv, tool_index):
    errs = []
    msgs = conv.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["messages listesi yok/boş"]
    body = [m for m in msgs if m.get("role") != "system"]
    if not body or body[0].get("role") != "user":
        errs.append("sohbet user mesajıyla başlamalı")
    last = body[-1] if body else {}
    if last.get("role") != "assistant" or not last.get("content"):
        errs.append("sohbet asistanın düz metin cevabıyla bitmeli")

    waiting = []
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            errs.append(f"mesaj {i}: bilinmeyen rol '{role}'")
            continue
        if role == "assistant" and "tool_calls" in m:
            if waiting:
                errs.append(f"mesaj {i}: önceki call'ların sonucu gelmeden yeni call")
            for c in m["tool_calls"]:
                fn = c.get("function", {})
                name, args = fn.get("name"), fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        errs.append(f"{name}: argüman JSON'u bozuk")
                        continue
                if name not in tool_index:
                    errs.append(f"tanımsız tool '{name}' (olanlar: {', '.join(tool_index)})")
                    continue
                params = tool_index[name]["parameters"]
                props = params.get("properties", {})
                for r in params.get("required", []):
                    if r not in args:
                        errs.append(f"{name}: zorunlu argüman eksik '{r}'")
                for k, v in args.items():
                    if k not in props:
                        errs.append(f"{name}: bilinmeyen argüman '{k}'")
                    else:
                        errs += [f"{name}: {e}" for e in check_value(v, props[k], k)]
                waiting.append(name)
        elif role == "tool":
            if not waiting:
                errs.append(f"mesaj {i}: call olmadan tool sonucu")
            else:
                exp = waiting.pop(0)
                if m.get("name") != exp:
                    errs.append(f"mesaj {i}: tool sonucu '{m.get('name')}' ama beklenen '{exp}'")
            if not m.get("content"):
                errs.append(f"mesaj {i}: tool sonucu boş")
        elif role in ("user", "assistant") and not m.get("content"):
            errs.append(f"mesaj {i}: {role} mesajı boş")
    if waiting:
        errs.append(f"sonucu yazılmamış call: {', '.join(waiting)}")

    text = json.dumps(conv, ensure_ascii=False)
    if MOJIBAKE_RE.search(text):
        errs.append("bozuk Türkçe karakter var (ör. 'Ã§', 'Ä±')")
    return errs


def fingerprint(conv):
    parts = [
        re.sub(r"\W+", " ", (m.get("content") or "").lower()).strip()
        for m in conv["messages"]
        if m.get("role") in ("user", "assistant")
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


# ------------------------------------------------------------------ main
def report(convs, labels, problems, tool_index):
    seen = {}
    for idx, conv in enumerate(convs):
        if idx in problems:  # broken conversations can't be compared reliably
            continue
        fp = fingerprint(conv)
        if fp in seen:
            problems.setdefault(idx, []).append(f"{labels[seen[fp]]} ile aynı (tekrar)")
        else:
            seen[fp] = idx

    n = len(convs)
    with_tool = sum(any("tool_calls" in m for m in c["messages"]) for c in convs)
    tool_counts = Counter(
        call["function"]["name"]
        for c in convs for m in c["messages"] for call in m.get("tool_calls", [])
    )
    multi = sum(
        sum(len(m.get("tool_calls", [])) for m in c["messages"]) >= 2 for c in convs
    )

    print(f"\n=== {n} sohbet ===")
    if n:
        ratio = 100 * with_tool / n
        flag = "✅" if ratio >= 40 else "❌ (en az %40 olmalı)"
        print(f"tool-call içeren : {with_tool} (%{ratio:.0f}) {flag}")
        print(f"tool'suz         : {n - with_tool}")
        print(f"2+ tool çağrılı  : {multi}")
        unused = [t for t in tool_index if t not in tool_counts]
        print("tool kullanımı   : " + ", ".join(f"{t}={tool_counts.get(t, 0)}" for t in tool_index))
        if unused:
            print(f"⚠️  hiç kullanılmayan tool: {', '.join(unused)}")
    if problems:
        print(f"\n❌ {len(problems)} sohbette hata var:")
        for idx in sorted(problems):
            for e in problems[idx]:
                print(f"  - {labels[idx]}: {e}")
    else:
        print("\n✅ Hata yok.")
    return not problems


def main():
    ap = argparse.ArgumentParser(description="FitKoç txt→JSONL converter + validator")
    ap.add_argument("input", nargs="?", help="sohbetler.txt")
    ap.add_argument("--out", help="output .jsonl (default: input name with .jsonl)")
    ap.add_argument("--check", help="validate an existing .jsonl file instead")
    ap.add_argument("--tools", default=str(DEFAULT_TOOLS))
    ap.add_argument("--kaynak", default="insan", choices=["insan", "ai"])
    a = ap.parse_args()

    tools = json.loads(Path(a.tools).read_text(encoding="utf-8"))
    tool_index = {t["function"]["name"]: t["function"] for t in tools}

    convs, labels, problems = [], [], {}
    if a.check:
        for no, line in enumerate(Path(a.check).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            labels.append(f"satır {no}")
            try:
                conv = json.loads(line)
            except json.JSONDecodeError as e:
                convs.append({"messages": []})
                problems[len(convs) - 1] = [f"geçersiz JSON ({e.msg})"]
                continue
            convs.append(conv)
            errs = validate(conv, tool_index)
            if errs:
                problems[len(convs) - 1] = errs
        ok = report(convs, labels, problems, tool_index)
        sys.exit(0 if ok else 1)

    if not a.input:
        ap.error("input file or --check is required")
    src = Path(a.input)
    for start, lines in parse_txt(src.read_text(encoding="utf-8")):
        conv, errs = block_to_conv(lines, tools, a.kaynak)
        convs.append(conv)
        labels.append(f"sohbet #{len(convs)} (satır {start})")
        if not errs:  # only validate structure once the text parses cleanly
            errs = validate(conv, tool_index)
        if errs:
            problems[len(convs) - 1] = errs

    ok = report(convs, labels, problems, tool_index)
    if not ok:
        print("\nHataları düzeltip tekrar çalıştır; dosya yazılmadı.")
        sys.exit(1)
    out = Path(a.out) if a.out else src.with_suffix(".jsonl")
    with out.open("w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n📄 {out} yazıldı ({len(convs)} satır).")


if __name__ == "__main__":
    main()
