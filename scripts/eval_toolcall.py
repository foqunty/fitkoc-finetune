#!/usr/bin/env python3
"""
Tool-call evaluation for FitKoç (Task 3). Standard library only, so the same
file runs locally and in the Colab eval notebook.

Turn-level test: every assistant turn of the hand-written test set becomes one
test case. The model sees the conversation up to that turn (with the real tool
results of earlier turns) and must either call the right tool(s) with the
right arguments, or answer in text when no tool is needed.

Metrics
  tool_dogru_%      turns that need a tool: the model called exactly the gold tool(s)
  arguman_%         turns that need a tool: right tool(s) AND arguments equal to gold
  gereksiz_cagri    turns that need NO tool, but the model called one
  kacan_cagri       turns that need a tool, but the model answered in text
  format_hatasi     output could not be parsed: broken <tool_call> JSON, unknown
                    tool, arguments that break the schema, or empty output
                    (counted separately so "worse format" is not mistaken for
                    "worse model")
"""
import json
import re

TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


# ------------------------------------------------------------------ turns
def build_turns(conv):
    """[(context_messages, gold_assistant_message)] for one conversation."""
    turns, msgs = [], conv["messages"]
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            turns.append((msgs[:i], m))
    return turns


def gold_calls(msg):
    return [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls", [])]


# ---------------------------------------------------------------- parsing
def _json_objects(text):
    """All top-level {...} JSON objects in text."""
    objs, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    objs.append(json.loads(text[start:i + 1]))
                except json.JSONDecodeError:
                    objs.append(None)
    return objs


def parse_output(text, tool_index):
    """Return (calls, format_error_reason). calls = [(name, args)], [] = text answer."""
    raw = (text or "").strip()
    for tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<eos>", "</s>"):
        raw = raw.replace(tok, "")
    raw = raw.strip()
    if not raw:
        return [], "bos_cikti"

    blocks = TOOL_TAG_RE.findall(raw)
    if blocks:  # Qwen / Hermes style
        objs = []
        for b in blocks:
            o = _json_objects(b)
            objs.append(o[0] if o else None)
    else:  # Llama / Gemma style: a bare JSON object with a "name"
        stripped = raw.strip("` \n")
        if stripped.startswith("json"):
            stripped = stripped[4:]
        if not stripped.lstrip().startswith("{"):
            return [], None  # plain text answer
        objs = _json_objects(stripped)
        if not any(isinstance(o, dict) and "name" in o for o in objs):
            return [], None

    calls = []
    for o in objs:
        if not isinstance(o, dict) or "name" not in o:
            return calls, "bozuk_json"
        args = o.get("arguments", o.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return calls, "bozuk_json"
        if o["name"] not in tool_index:
            return calls, "bilinmeyen_tool"
        if not isinstance(args, dict):
            return calls, "bozuk_json"
        bad = schema_errors(o["name"], args, tool_index)
        calls.append((o["name"], args))
        if bad:
            return calls, "sema_disi_arguman"
    return calls, None


def schema_errors(name, args, tool_index):
    params = tool_index[name]["parameters"]
    props, errs = params.get("properties", {}), []
    for r in params.get("required", []):
        if r not in args:
            errs.append(f"eksik:{r}")
    for k, v in args.items():
        p = props.get(k)
        if p is None:
            errs.append(f"bilinmeyen:{k}")
        elif "enum" in p and v not in p["enum"]:
            errs.append(f"enum:{k}")
        elif p.get("type") == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            errs.append(f"tip:{k}")
        elif p.get("type") == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            errs.append(f"tip:{k}")
        elif p.get("type") == "array" and not isinstance(v, list):
            errs.append(f"tip:{k}")
    return errs


# ---------------------------------------------------------------- scoring
def _norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return float(s)
        except ValueError:
            return s.replace("ı", "i").replace("ş", "s").replace("ç", "c").replace("ğ", "g").replace("ü", "u").replace("ö", "o")
    if isinstance(v, list):
        return sorted(str(_norm(x)) for x in v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def args_equal(a, b):
    return _norm(a) == _norm(b)


def score_turn(gold_msg, output_text, tool_index):
    gold = gold_calls(gold_msg)
    pred, ferr = parse_output(output_text, tool_index)
    r = {"gold_tool": bool(gold), "pred_tool": bool(pred), "format_hatasi": ferr,
         "gold": [n for n, _ in gold], "pred": [n for n, _ in pred]}
    if gold:
        r["tool_dogru"] = ferr is None and sorted(n for n, _ in pred) == sorted(n for n, _ in gold)
        ok = r["tool_dogru"]
        if ok:
            remaining = list(pred)
            for n, a in gold:
                match = next((p for p in remaining if p[0] == n and args_equal(p[1], a)), None)
                if match is None:
                    ok = False
                    break
                remaining.remove(match)
        r["arguman_dogru"] = ok
        r["kacan_cagri"] = not pred and ferr is None
    else:
        r["gereksiz_cagri"] = bool(pred)
        # follow-up question: the hand-written coach asks something here (e.g. "Cinsiyetin ne?").
        # Rough check: did the model answer in text and also ask a question?
        r["gold_soru"] = "?" in (gold_msg.get("content") or "")
        if r["gold_soru"]:
            r["takip_sorusu"] = not pred and not ferr and "?" in (output_text or "")
    return r


def summarize(results):
    need = [r for r in results if r["gold_tool"]]
    free = [r for r in results if not r["gold_tool"]]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    fmt = [r["format_hatasi"] for r in results if r["format_hatasi"]]
    return {
        "turn_sayisi": len(results),
        "tool_gereken_turn": len(need),
        "tool_gerekmeyen_turn": len(free),
        "tool_dogru_%": pct([r["tool_dogru"] for r in need]),
        "arguman_%": pct([r["arguman_dogru"] for r in need]),
        "kacan_cagri": sum(r["kacan_cagri"] for r in need),
        "gereksiz_cagri": sum(r["gereksiz_cagri"] for r in free),
        "dogru_metin_cevap_%": pct([not r["gereksiz_cagri"] and not r["format_hatasi"] for r in free]),
        "takip_sorusu_gereken_turn": sum(r.get("gold_soru", False) for r in free),
        "takip_sorusu_%": pct([r["takip_sorusu"] for r in free if r.get("gold_soru")]),
        "format_hatasi": len(fmt),
        "format_hatasi_turleri": {k: fmt.count(k) for k in sorted(set(fmt))},
    }


if __name__ == "__main__":  # self-test
    tools = json.load(open("data/tools.json", encoding="utf-8"))
    ti = {t["function"]["name"]: t["function"] for t in tools}
    gold = {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 3, "ortam": "salon"}}}]}
    txt = {"role": "assistant", "content": "Selam kral"}
    cases = [
        (gold, '<tool_call>\n{"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 3, "ortam": "salon"}}\n</tool_call>'),
        (gold, '<tool_call>\n{"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 4}}\n</tool_call>'),
        (gold, '{"name": "antrenman_programi_olustur", "parameters": {"gun_sayisi": "3", "ortam": "salon"}}'),
        (gold, "Kaç gün gidebilirsin kanka?"),
        (gold, '<tool_call>\n{"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 3,\n</tool_call>'),
        (txt, "Selam kanka, nasılsın?"),
        (txt, '<tool_call>{"name": "egzersiz_ara", "arguments": {"kas_grubu": "gogus"}}</tool_call>'),
        (txt, '<tool_call>{"name": "uydurma_tool", "arguments": {}}</tool_call>'),
    ]
    res = [score_turn(g, o, ti) for g, o in cases]
    for r in res:
        print(r)
    s = summarize(res)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    assert s["tool_dogru_%"] == 40.0 and s["arguman_%"] == 20.0 and s["kacan_cagri"] == 1
    assert s["gereksiz_cagri"] == 1 and s["format_hatasi"] == 3
    print("self-test ok")
