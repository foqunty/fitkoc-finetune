#!/usr/bin/env python3
"""
Tool-call evaluation for FitKoç (Task 3). Standard library only, so the same
file runs locally and in the Colab eval notebook.

Turn-level test: every assistant turn of a test set becomes one test case. The
model sees the conversation up to that turn (with the tool results of earlier
turns) and must either call the right tool(s) with the right arguments, or
answer in text when no tool is needed.

Scorer v2 (2026-12-03). Numbers from scorer v1 are not comparable and are kept
apart in the README. Changes: schema ranges (minimum/maximum, array items) are
checked; "did not call a tool" is no longer reported as "answered correctly"
(text answers go to human review); invented arguments, follow-up questions and
whether tool-result numbers reach the final answer are measured separately.

Metrics
  tool_dogru_%           turns that need a tool: the model called exactly the gold tool(s)
  arguman_%              ... AND every argument equals gold (strict: an extra or a missing
                         optional field counts as wrong)
  arguman_esnek_%        ... required arguments and the arguments both sides set are equal;
                         leaving out an optional field is not an error
  kacan_cagri            turns that need a tool, but the model answered in text
  gereksiz_cagri         turns that need NO tool, but the model called one
  arac_cagirmadi_%       turns that need no tool: the model answered in text without a
                         format error. This only says "no tool", not "good answer".
  metin_uygun_%          turns that need no tool: a person marked the text answer as fitting
                         (None until a review file is given; see review_rows / load_review)
  takip_sorusu_%         (v2.1: a request like "boyunu ve kilonu yaz" counts, not only "?")
                         turns where the hand-written coach asks for missing info: the model
                         answered in text and asked a question too
  uydurma_arguman        model tool calls with a value nobody gave: a number that is not in
                         any user message, earlier tool result or earlier coach message, or a
                         list item (day, food) that is not in the conversation. A rough check:
                         on the 21 hand-written gold calls it flags 4 (3x a default
                         ogun_sayisi=4 nobody asked for, 1x days the coach described in words)
  sonuc_aktarma_%        final answers right after kalori_hesapla: the answer contains the
                         tool's daily calories and protein numbers
  format_hatasi          output could not be used: broken <tool_call> JSON, unknown tool,
                         arguments that break the schema, or empty output (counted separately
                         so "worse format" is not mistaken for "worse model")
"""
import json
import re

SCORER_VERSION = "v2.3 (2026-12-03)"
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


def _type_ok(p, v):
    t = p.get("type")
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "string":
        return isinstance(v, str)
    if t == "array":
        return isinstance(v, list)
    if t == "boolean":
        return isinstance(v, bool)
    return True


def schema_errors(name, args, tool_index):
    """Required fields, unknown fields, enum, type, minimum/maximum and array item types."""
    params = tool_index[name]["parameters"]
    props, errs = params.get("properties", {}), []
    for r in params.get("required", []):
        if r not in args:
            errs.append(f"eksik:{r}")
    for k, v in args.items():
        p = props.get(k)
        if p is None:
            errs.append(f"bilinmeyen:{k}")
        elif not _type_ok(p, v):
            errs.append(f"tip:{k}")
        elif "enum" in p and v not in p["enum"]:
            errs.append(f"enum:{k}")
        elif "minimum" in p and v < p["minimum"]:
            errs.append(f"aralik:{k}")
        elif "maximum" in p and v > p["maximum"]:
            errs.append(f"aralik:{k}")
        elif p.get("type") == "array" and "items" in p and not all(_type_ok(p["items"], x) for x in v):
            errs.append(f"tip:{k}[]")
    return errs


# ---------------------------------------------------------------- scoring
_TR = str.maketrans("ıişçğüöâIİŞÇĞÜÖ", "iiscguoaiiscguo")


def _fold(s):
    return s.lower().translate(_TR)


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
            return _fold(s)
    if isinstance(v, list):
        return sorted(str(_norm(x)) for x in v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def args_equal(a, b):
    return _norm(a) == _norm(b)


def args_equal_lenient(pred, gold, required):
    """Required fields equal and no conflict on fields both set; a left-out optional field is fine."""
    for k in required:
        if k not in pred or k not in gold or _norm(pred[k]) != _norm(gold[k]):
            return False
    return all(_norm(pred[k]) == _norm(gold[k]) for k in pred.keys() & gold.keys())


_WORDS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10,
          "yarim": 0.5}
_DAYS = ("pazartesi", "sali", "carsamba", "persembe", "cuma(?!rtesi)", "cumartesi", "pazar(?!tesi)")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def context_numbers(ctx):
    """Numbers the conversation gave: user messages, earlier tool results and the coach's own
    earlier text (a value the coach proposed and the user accepted). Adds 1,80 m -> 180 cm,
    1 saat -> 60 dk and the number of weekdays named in one message ("salı ve cuma" -> 2)."""
    nums = set()
    for m in ctx:
        if m["role"] not in ("user", "tool", "assistant"):
            continue
        text = _fold(m.get("content") or "")
        days = {d for d in _DAYS if re.search(rf"\b{d}", text)}
        if days:
            nums.add(float(len(days)))
        for tok in _NUM_RE.findall(text):
            nums.add(float(tok.replace(",", ".")))
            if re.fullmatch(r"\d+[.]\d{3}", tok):  # 2.350 written with a thousands dot
                nums.add(float(tok.replace(".", "")))
        for w in re.findall(r"[a-z]+", text):
            if w in _WORDS:
                nums.add(float(_WORDS[w]))
        for n in list(nums):
            if 1 < n < 2.5:
                nums.add(round(n * 100))  # height in metres
        for a, b in re.findall(r"(\d+(?:[.,]\d+)?|bir|iki|uc|yarim)\s*(bucuk)?\s*saat", text):
            h = float(_WORDS.get(a, 0) or a.replace(",", ".")) + (0.5 if b else 0)
            nums.add(round(h * 60))
    return nums


def _context_text(ctx):
    return _fold(" ".join(m.get("content") or "" for m in ctx if m["role"] in ("user", "tool", "assistant")))


def invented_args(name, args, ctx, tool_index):
    """Argument values that do not come from the conversation: numbers and list items."""
    props = tool_index[name]["parameters"].get("properties", {})
    nums, text, bad = context_numbers(ctx), _context_text(ctx), []
    for k, v in args.items():
        t = props.get(k, {}).get("type")
        if t in ("integer", "number") and isinstance(v, (int, float)) and not isinstance(v, bool):
            ok = float(v) in nums or (v >= 100 and any(abs(n - v) <= 0.03 * v for n in nums))
            if not ok:
                bad.append(f"{k}={v}")
        elif t == "array" and isinstance(v, list):
            for x in v:
                if isinstance(x, str) and _fold(x).strip()[:4] not in text:
                    bad.append(f"{k}:{x}")
    return bad


def _last_tool_result(ctx):
    """(tool name, parsed result) when the context ends with tool messages, else None."""
    if not ctx or ctx[-1]["role"] != "tool":
        return None
    i = len(ctx) - 1
    while i >= 0 and ctx[i]["role"] == "tool":
        i -= 1
    names = [c["function"]["name"] for c in ctx[i].get("tool_calls", [])] if i >= 0 else []
    results = []
    for m, n in zip(ctx[i + 1:], names):
        try:
            results.append((n, json.loads(m["content"])))
        except (json.JSONDecodeError, TypeError):
            pass
    return results


def _mentions(text, n):
    n = int(round(n))
    forms = {str(n), f"{n:,}".replace(",", "."), f"{n:,}"}
    return any(re.search(rf"(?<![\d.,]){re.escape(f)}(?![\d])", text) for f in forms)


def _number_forms(n):
    n = int(round(n))
    return [re.escape(f) for f in {str(n), f"{n:,}".replace(",", "."), f"{n:,}"}]


_KCAL = r"(k?cal|kkal|kalori)"
_GRAM = r"(g|gr|gram)\b"


def mentions_kcal(text, n):
    """n written as calories: "2300 kalori", "2.300 kcal", "kalori ihtiyacın 2300" (not "2300 gram")."""
    for f in _number_forms(n):
        num = rf"(?<![\d.,]){f}(?![\d])"
        if re.search(num + rf"\s*{_KCAL}", text, re.I):
            return True
        if re.search(rf"{_KCAL}[^\d]{{0,25}}" + num + rf"(?!\s*{_GRAM})", text, re.I):
            return True
    return False


def mentions_grams(text, n):
    """n written as grams: "128 g", "128 gram"."""
    return any(re.search(rf"(?<![\d.,]){f}(?![\d])\s*{_GRAM}", text, re.I) for f in _number_forms(n))


_NUM = r"(?<![\d.,])(\d{1,3}(?:[.,]\d{3})+|\d+)(?![\d])"


def _to_int(x):
    return int(re.sub(r"[.,]", "", x))


def other_values(text, kcal, protein):
    """Calories or protein grams in the text that contradict the tool's values (more than 10 % off):
    "2350 kcal ve 134 g protein ... ama sen 1500 kcal ve 30 g protein al" -> [1500 kcal, 30 g protein]."""
    out = []
    for m in re.finditer(_NUM + rf"\s*{_KCAL}", text, re.I):
        v = _to_int(m.group(1))
        if v >= 500 and abs(v - kcal) > 0.10 * kcal:
            out.append(f"{v} kcal")
    if protein:
        num = _NUM.replace("(\\d{1,3}", "(?P<n>\\d{1,3}", 1)
        pats = [num + rf"\s*{_GRAM}\s*protein", r"protein\D{0,12}" + num + rf"\s*{_GRAM}"]
        for m in (m for p in pats for m in re.finditer(p, text, re.I)):
            v = _to_int(m.group("n"))
            if abs(v - protein) > 0.10 * protein:
                out.append(f"{v} g protein")
    return out


def result_numbers_carried(ctx, output_text):
    """For a final answer after kalori_hesapla: are gunluk_kalori (as calories) and protein_g (as grams)
    in the answer? Numbers with swapped units ("134 kalori, 2350 g protein") do not count.
    None when the turn is not such an answer."""
    res = _last_tool_result(ctx)
    if not res:
        return None
    for name, r in res:
        if name == "kalori_hesapla" and isinstance(r, dict) and "gunluk_kalori" in r:
            text = output_text or ""
            return (mentions_kcal(text, r["gunluk_kalori"]) and ("protein_g" not in r or mentions_grams(text, r["protein_g"]))
                    and not other_values(text, r["gunluk_kalori"], r.get("protein_g")))
    return None


def _items(name, r):
    """The things a user asked for in a tool result: exercise names or meal foods."""
    if name == "egzersiz_ara" and isinstance(r, list):
        return [x["ad"] for x in r if isinstance(x, dict) and "ad" in x]
    if name == "antrenman_programi_olustur" and isinstance(r, dict) and isinstance(r.get("gunler"), dict):
        return [re.sub(r"\s+\d.*$", "", e).strip() for v in r["gunler"].values() for e in str(v).split(", ")]
    if name == "beslenme_plani_olustur" and isinstance(r, dict) and isinstance(r.get("ogunler"), dict):
        out = []
        for v in r["ogunler"].values():
            for e in re.split(r", |; | ve ", str(v)):
                e = re.sub(r"\([^)]*\)", "", e)
                e = re.sub(r"^[\d\-,/ ]+(g|ml)?\s*", "", e).strip()
                if e:
                    out.append(" ".join(e.split()[:2]))
        return out
    return []


def result_content_carried(ctx, output_text):
    """For a final answer after egzersiz_ara, antrenman_programi_olustur or beslenme_plani_olustur:
    does it name at least one exercise / food from the result? None for other turns."""
    res = _last_tool_result(ctx)
    if not res:
        return None
    items = [i for n, r in res for i in _items(n, r)]
    if not items:
        return None
    t = _fold(output_text or "")
    return any(_fold(i) in t for i in items if len(i) >= 3)


# a request for info without "?": "boyunu ve kilonu yaz", "söyler misin", "paylaşır mısın"
_ASK_RE = re.compile(r"\b(yaz|soyle|paylas|belirt|gonder|ilet|bildir|ver)"
                     r"(in|iniz|sana|ar misin|er misin|r misin|ir misin|mani|meni|irsen|ersen|rsen|rseniz|arsan|rsan)?\b")


def asks_for_info(text):
    t = _fold(text or "")
    return "?" in t or bool(_ASK_RE.search(t))


# words that show which field a question is about
FIELD_WORDS = {
    "kas_grubu": ["kas", "bolge", "grub", "gogus", "sirt", "bacak", "omuz", "karin"],
    "gun_sayisi": ["gun"], "cinsiyet": ["cinsiyet", "kadin", "erkek"], "yas": ["yas"],
    "boy_cm": ["boy"], "kilo_kg": ["kilo"], "aktivite": ["hareket", "aktivite", "aktif", "spor"],
    "hedef": ["hedef"],
    # a missing calorie target can be asked directly or computed from body data first (as the gold answer does)
    "gunluk_kalori": ["kalori", "yas", "boy", "kilo", "cinsiyet"],
}


def asks_for_missing(text, missing):
    """The answer asks for info AND names at least one field that is really missing."""
    t = _fold(text or "")
    return asks_for_info(text) and any(re.search(rf"\b{w}", t) for f in missing for w in FIELD_WORDS.get(f, [f]))


def args_cover_gold(pred, gold):
    """Every argument of the gold call (= what the user said) is in the model call with the same value."""
    return all(k in pred and _norm(pred[k]) == _norm(v) for k, v in gold.items())


def score_turn(gold_msg, output_text, tool_index, ctx=None):
    gold = gold_calls(gold_msg)
    pred, ferr = parse_output(output_text, tool_index)
    r = {"gold_tool": bool(gold), "pred_tool": bool(pred), "format_hatasi": ferr,
         "gold": [n for n, _ in gold], "pred": [n for n, _ in pred]}
    if gold:
        r["tool_dogru"] = ferr is None and sorted(n for n, _ in pred) == sorted(n for n, _ in gold)
        strict = lenient = r["tool_dogru"]
        if r["tool_dogru"]:
            rem_s, rem_l = list(pred), list(pred)
            for n, a in gold:
                req = tool_index[n]["parameters"].get("required", [])
                ms = next((p for p in rem_s if p[0] == n and args_equal(p[1], a)), None)
                ml = next((p for p in rem_l if p[0] == n and args_equal_lenient(p[1], a, req)), None)
                strict = strict and ms is not None
                lenient = lenient and ml is not None
                if ms:
                    rem_s.remove(ms)
                if ml:
                    rem_l.remove(ml)
        r["arguman_dogru"] = strict
        r["arguman_esnek"] = lenient
        r["kacan_cagri"] = not pred and ferr is None
    else:
        r["gereksiz_cagri"] = bool(pred)
        r["arac_cagirmadi"] = not pred and ferr is None
        # follow-up question: the hand-written coach asks something here (e.g. "Cinsiyetin ne?").
        r["gold_soru"] = asks_for_info(gold_msg.get("content"))
        if r["gold_soru"]:
            r["takip_sorusu"] = not pred and not ferr and asks_for_info(output_text)
    if ctx is not None:
        r["uydurma"] = [f"{n}:{x}" for n, a in pred if n in tool_index for x in invented_args(n, a, ctx, tool_index)]
        if not gold and not pred and not ferr:
            carried = result_numbers_carried(ctx, output_text)
            if carried is not None:
                r["sonuc_aktarma"] = carried
    return r


def summarize(results, review=None):
    """review: {turn index: True/False} from a person, for text answers (see load_review)."""
    need = [r for r in results if r["gold_tool"]]
    free = [r for r in results if not r["gold_tool"]]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    fmt = [r["format_hatasi"] for r in results if r["format_hatasi"]]
    calls = [r for r in results if r["pred_tool"] and "uydurma" in r]
    review = review or {}
    free_idx = [i for i, r in enumerate(results) if not r["gold_tool"]]
    judged = [review[i] for i in free_idx if i in review]
    return {
        "scorer": SCORER_VERSION,
        "turn_sayisi": len(results),
        "tool_gereken_turn": len(need),
        "tool_gerekmeyen_turn": len(free),
        "tool_dogru_%": pct([r["tool_dogru"] for r in need]),
        "arguman_%": pct([r["arguman_dogru"] for r in need]),
        "arguman_esnek_%": pct([r["arguman_esnek"] for r in need]),
        "kacan_cagri": sum(r["kacan_cagri"] for r in need),
        "gereksiz_cagri": sum(r["gereksiz_cagri"] for r in free),
        "arac_cagirmadi_%": pct([r["arac_cagirmadi"] for r in free]),
        "metin_uygun_%": pct(judged) if len(judged) == len(free_idx) and judged else None,
        "metin_incelenen": f"{len(judged)}/{len(free_idx)}",
        "takip_sorusu_gereken_turn": sum(r.get("gold_soru", False) for r in free),
        "takip_sorusu_%": pct([r["takip_sorusu"] for r in free if r.get("gold_soru")]),
        "modelin_cagri_yaptigi_turn": len(calls),
        "uydurma_arguman": sum(bool(r["uydurma"]) for r in calls),
        "uydurma_arguman_%": pct([bool(r["uydurma"]) for r in calls]),
        "sonuc_aktarma_turn": sum("sonuc_aktarma" in r for r in results),
        "sonuc_aktarma_%": pct([r["sonuc_aktarma"] for r in results if "sonuc_aktarma" in r]),
        "format_hatasi": len(fmt),
        "format_hatasi_turleri": {k: fmt.count(k) for k in sorted(set(fmt))},
    }


# ------------------------------------------------------------ human review
def review_rows(turns, outputs, results):
    """Rows for a person to judge the text answers (turns that need no tool).
    Fill "uygun" with e (fits) or h (does not fit); "not" is free text."""
    rows = []
    for i, ((ctx, gold), out, r) in enumerate(zip(turns, outputs, results)):
        if r["gold_tool"]:
            continue
        last_user = next((m["content"] for m in reversed(ctx) if m["role"] == "user"), "")
        prev_coach = next((m.get("content") or "[tool call]" for m in reversed(ctx) if m["role"] == "assistant"), "")
        tool_before = ctx and ctx[-1]["role"] == "tool"
        rows.append({"turn": i, "onceki_koc": prev_coach, "kullanici": last_user,
                     "tool_sonucu_var": "evet" if tool_before else "",
                     "beklenen_koc_cevabi": gold.get("content") or "", "model_cevabi": out,
                     "otomatik": "tool cagirdi" if r["pred_tool"] else ("format hatasi" if r["format_hatasi"] else "metin"),
                     "uygun": "", "not": ""})
    return rows


def load_review(path):
    """CSV/JSONL with columns turn, uygun (e/h, evet/hayir, 1/0, true/false) -> {turn: bool}."""
    import csv
    yes, no = {"e", "evet", "1", "true", "y", "yes"}, {"h", "hayir", "hayır", "0", "false", "n", "no"}
    from pathlib import Path
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = [json.loads(l) for l in text.splitlines() if l.strip()] if path.endswith(".jsonl") else list(csv.DictReader(text.splitlines()))
    out = {}
    for row in rows:
        v = str(row.get("uygun", "")).strip().lower()
        if v in yes:
            out[int(row["turn"])] = True
        elif v in no:
            out[int(row["turn"])] = False
    return out


if __name__ == "__main__":  # quick self-test; the full tests are in tests/test_eval_toolcall.py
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
    s = summarize([score_turn(g, o, ti) for g, o in cases])
    print(json.dumps(s, ensure_ascii=False, indent=1))
    assert s["tool_dogru_%"] == 40.0 and s["arguman_%"] == 20.0 and s["kacan_cagri"] == 1
    assert s["gereksiz_cagri"] == 1 and s["format_hatasi"] == 3 and s["metin_uygun_%"] is None
    print("self-test ok")
