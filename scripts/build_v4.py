#!/usr/bin/env python3
"""
Build the v4 training set (not trained yet): data/sentetik_v4.jsonl. The v3 set (data/sentetik.jsonl) is not changed.

  python3 scripts/build_v4.py

What changes against v3 (see docs/v4_data_plan.md):
1. Calculate -> see the result -> plan. In v3, 14 conversations call kalori_hesapla and
   beslenme_plani_olustur in the same assistant turn, so the plan's calorie target is written before the
   calculation comes back. Here the plan call is moved to its own turn after the calculation result.
2. Calorie gap. When the stored plan is more than 10 % off the target and the answer does not say so,
   one sentence with the difference is added to the answer (same rule as the app's note).
3. New AI-written conversations (data/sentetik_src_v4/*.txt): ask first when info is missing, then call;
   unknown allergens (the answer passes on the tool's warning and invents no menu); text-only answers to
   questions that need no tool. "call+:" in the source starts a new call after the previous result.
4. The app's system prompt ("FitCoach", data/templates/system_prompt_app.txt), so training and use match.
Tool results come from scripts/fitkoc_tools.py, so every result matches the real tools.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_sentetik import render  # noqa: E402
from fitkoc_tools import calistir  # noqa: E402
from txt2jsonl import validate  # noqa: E402

V3 = ROOT / "data" / "sentetik.jsonl"
SRC = ROOT / "data" / "sentetik_src_v4"
OUT = ROOT / "data" / "sentetik_v4.jsonl"
APP_PROMPT = (ROOT / "data" / "templates" / "system_prompt_app.txt").read_text(encoding="utf-8").strip()
TAG_RE = re.compile(r"^(user|koç|call\+?):\s*(.*)$")
CALL_RE = re.compile(r"^([a-z_]+)\s*(\{.*\})\s*$")
PH_RE = re.compile(r"\{\{(\w+)\}\}")


def gap_note(res):
    """'' or one sentence when the stored plan is more than 10 % off the calorie target."""
    if not isinstance(res, dict) or "ogunler" not in res:
        return ""
    t, y = res["hedef_kalori"], res["yaklasik_kalori"]
    if abs(y - t) <= 0.10 * t:
        return ""
    if y > t:
        return f" Not: bu plan yaklaşık {y} kcal, hedefin {t} kcal; günde yaklaşık {y - t} kcal fazla, porsiyonları biraz küçült."
    return f" Not: bu plan yaklaşık {y} kcal, hedefin {t} kcal; günde yaklaşık {t - y} kcal eksik, bir ara öğün ekle."


def values(name, res):
    if name == "beslenme_plani_olustur" and "ogunler" not in res:
        return {"plan_uyari": res["uyari"], "fark": ""}
    v = render(name, res)
    if name == "beslenme_plani_olustur":
        v["fark"] = gap_note(res)
    return v


def fill(text, vals, where):
    def sub(m):
        if m.group(1) not in vals:
            raise ValueError(f"{where}: '{{{{{m.group(1)}}}}}' doldurulamadı")
        return str(vals[m.group(1)])
    return PH_RE.sub(sub, text)


# ------------------------------------------------------------------ 1 + 2: the v3 conversations
def make_sequential(msgs):
    """Split an assistant turn that calls kalori_hesapla and then beslenme_plani_olustur."""
    out, i, changed = [], 0, False
    while i < len(msgs):
        m = msgs[i]
        calls = m.get("tool_calls") or []
        names = [c["function"]["name"] for c in calls]
        if "kalori_hesapla" in names and "beslenme_plani_olustur" in names[names.index("kalori_hesapla") + 1:]:
            cut = names.index("beslenme_plani_olustur", names.index("kalori_hesapla") + 1)
            results = msgs[i + 1:i + 1 + len(calls)]
            kcal = json.loads(results[names.index("kalori_hesapla")]["content"])["gunluk_kalori"]
            first = dict(m, tool_calls=calls[:cut])
            second_calls = [json.loads(json.dumps(c)) for c in calls[cut:]]
            for c in second_calls:
                if c["function"]["name"] == "beslenme_plani_olustur":
                    c["function"]["arguments"]["gunluk_kalori"] = kcal  # from the result, not a guess
            second = {"role": "assistant", "tool_calls": second_calls}
            second_results = [{"role": "tool", "name": c["function"]["name"],
                               "content": json.dumps(calistir(c["function"]["name"], c["function"]["arguments"]),
                                                     ensure_ascii=False)} for c in second_calls]
            out += [first, *results[:cut], second, *second_results]
            i += 1 + len(calls)
            changed = True
            continue
        out.append(m)
        i += 1
    return out, changed


def add_gap_notes(msgs):
    n, last_plan = 0, None
    for m in msgs:
        if m["role"] == "tool" and m.get("name") == "beslenme_plani_olustur":
            last_plan = json.loads(m["content"])
        elif m["role"] == "assistant" and m.get("content") and not m.get("tool_calls") and last_plan:
            note = gap_note(last_plan)
            if note and str(last_plan["yaklasik_kalori"]) not in m["content"]:
                m["content"] = m["content"].rstrip() + "\n" + note.strip()
                n += 1
            last_plan = None
    return n


# ------------------------------------------------------------------ 3: new conversations
def build_block(lines, where):
    msgs = [{"role": "system", "content": APP_PROMPT}]
    vals, pending = {}, []

    def flush():
        nonlocal pending
        if pending:
            msgs.append({"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in pending]})
            msgs.extend({"role": "tool", "name": n, "content": json.dumps(r, ensure_ascii=False)} for n, _, r in pending)
            pending = []

    for no, tag, body in lines:
        w = f"{where}:{no}"
        if tag.startswith("call"):
            if tag == "call+":
                flush()
            m = CALL_RE.match(fill(body, vals, w))
            if not m:
                raise ValueError(f"{w}: call formatı bozuk")
            name, args = m.group(1), json.loads(m.group(2))
            res = calistir(name, args)
            pending.append((name, args, res))
            vals.update(values(name, res))
            continue
        flush()
        role = "user" if tag == "user" else "assistant"
        text = fill(body, vals, w).strip()
        if msgs[-1]["role"] == role and "tool_calls" not in msgs[-1]:
            msgs[-1]["content"] += "\n" + text
        else:
            msgs.append({"role": role, "content": text})
    flush()
    return msgs


def read_source():
    convs = []
    for f in sorted(SRC.glob("*.txt")):
        block, start = [], None
        for no, raw in enumerate(f.read_text(encoding="utf-8").splitlines() + ["---"], 1):
            line = raw.rstrip()
            if not line.strip() or line.startswith("#"):
                continue
            if line.strip() == "---":
                if block:
                    convs.append((f"{f.stem.split('_')[0]}-{len(convs) + 1:03d}", build_block(block, f"{f.name}:{start}")))
                block, start = [], None
                continue
            m = TAG_RE.match(line.strip())
            if m:
                start = start or no
                block.append((no, m.group(1), m.group(2)))
            elif block:
                n, t, b = block[-1]
                block[-1] = (n, t, b + "\n" + line.strip())
            else:
                raise ValueError(f"{f.name}:{no}: etiketsiz satır")
    return convs


def stats(rows):
    c = Counter()
    for r in rows:
        msgs = r["messages"]
        first = next(m for m in msgs if m["role"] == "assistant")
        c["first_answer_is_call"] += bool(first.get("tool_calls"))
        for j, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            calls = [x["function"]["name"] for x in m.get("tool_calls") or []]
            c["assistant_turns"] += 1
            c["call_turns"] += bool(calls)
            c["questions"] += bool(not calls and "?" in (m.get("content") or "") and j + 1 < len(msgs))
            if "kalori_hesapla" in calls and "beslenme_plani_olustur" in calls:
                c["calc_and_plan_same_turn"] += 1
    return dict(c, conversations=len(rows))


def main():
    tools = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
    tool_index = {t["function"]["name"]: t["function"] for t in tools}
    v3 = [json.loads(l) for l in V3.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, seq, gaps = [], 0, 0
    for r in v3:
        r = json.loads(json.dumps(r))
        r["messages"], changed = make_sequential(r["messages"])
        seq += changed
        gaps += add_gap_notes(r["messages"])
        r["messages"][0] = {"role": "system", "content": APP_PROMPT}
        out.append(r)
    new = read_source()
    for cid, msgs in new:
        out.append({"id": cid, "messages": msgs, "tools": tools, "kaynak": "ai-v4", "kontrol": "-"})
    errs = {r["id"]: e for r in out for e in [validate(r, tool_index)] if e}
    if errs:
        sys.exit(json.dumps(errs, ensure_ascii=False, indent=1))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    report = {"v3": stats(v3), "v4": stats(out), "made_sequential": seq, "gap_notes_added": gaps, "new_conversations": len(new)}
    (ROOT / "results" / "v4_data_stats.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} conversations)")


if __name__ == "__main__":
    main()
