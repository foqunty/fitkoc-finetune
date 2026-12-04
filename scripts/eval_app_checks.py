"""Replay saved tool-call outputs through the FitCoach app's checks (no new model runs).

The app (github.com/foqunty/fitkoc-app, backend/app/grounding.py) does not run a call whose required
value (age, weight, days per week, ...) the user never gave for that field; the model is told to ask.
This script takes the outputs already saved by eval_ollama.py on the hand-written test set and asks,
per turn, whether at least one of the model's calls would still run in the app.

  unnecessary_model : turns where the gold answer is text but the model called a tool (as in the README)
  unnecessary_app   : of those, turns where a call would still run after the app's check
  needed_blocked    : turns where a call was needed and the model called, but the app blocks every call

Not measured: what the model says after a blocked call (in the app it is told to ask).
Usage: python3 scripts/eval_app_checks.py [--app ../fitkoc-app]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_toolcall as ET  # noqa: E402

KEY = "tool_call_live_tools"
TEST = "data/sohbetler_live_tools.jsonl"
MODELS = {"base": "qwen3-4b-base", "v3": "qwen3-4b-fitkoc", "v4": "qwen3-4b-fitkoc-v4"}


def load_turns():
    convs = [json.loads(l) for l in (ROOT / TEST).read_text(encoding="utf-8").splitlines() if l]
    return [t for c in convs for t in (ET.build_turns(c)[-1:] if c.get("sadece_son_turn") else ET.build_turns(c))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default=str(ROOT.parent / "fitkoc-app"))
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.app) / "backend" / "app"))
    import grounding  # noqa: E402

    tools = json.loads((ROOT / "data/tools.json").read_text(encoding="utf-8"))
    schemas = {t["function"]["name"]: t["function"] for t in tools}
    tool_index = {n: s for n, s in schemas.items()}
    turns = load_turns()
    out = {}
    for label, name in MODELS.items():
        rows = [json.loads(l) for l in (ROOT / f"results/ollama/private/{name}_{KEY}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        assert len(rows) == len(turns), (name, len(rows), len(turns))
        c = {"text_turns": 0, "unnecessary_model": 0, "unnecessary_app": 0, "call_turns": 0,
             "needed_called": 0, "needed_blocked": 0, "examples_blocked": []}
        for (ctx, gold), r in zip(turns, rows):
            assert r["gold"] == gold
            history = [m for m in ctx if m["role"] != "system"]
            calls, _ = ET.parse_output(r["output"], tool_index)
            runs = []
            for n, args in calls:
                schema = schemas.get(n)
                if schema is None or not isinstance(args, dict):
                    runs.append(False)  # unknown tool / bad args: the app cannot run it either
                    continue
                _, missing, _ = grounding.check_call(n, args, schema, history)
                runs.append(not missing)
            any_runs = any(runs)
            if ET.gold_calls(gold):
                c["call_turns"] += 1
                if calls:
                    c["needed_called"] += 1
                    c["needed_blocked"] += not any_runs
            else:
                c["text_turns"] += 1
                if calls:
                    c["unnecessary_model"] += 1
                    c["unnecessary_app"] += any_runs
                    if not any_runs and len(c["examples_blocked"]) < 3:
                        c["examples_blocked"].append({"user": history[-1].get("content", "")[:80] if history else "",
                                                      "call": calls[0][0]})
        out[label] = c
    (ROOT / "results/ollama/app_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'model':6} {'unnecessary (model)':>20} {'after app check':>16} {'needed calls blocked':>21}")
    for k, c in out.items():
        print(f"{k:6} {c['unnecessary_model']:>14}/{c['text_turns']} {c['unnecessary_app']:>12}/{c['text_turns']} "
              f"{c['needed_blocked']:>15}/{c['needed_called']}")


if __name__ == "__main__":
    main()
