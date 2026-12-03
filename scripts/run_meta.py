#!/usr/bin/env python3
"""
Run metadata: which exact model, data and code a result belongs to.

  python3 scripts/run_meta.py     ->  results/run_metadata.json

eval_meta() is also stored inside every new eval summary (eval_scenarios.py, eval_ollama.py).
Standard library only; Hugging Face is read through its public API (no token).
"""
import json
import platform
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLLAMA = "http://localhost:11434"
from eval_toolcall import SCORER_VERSION  # noqa: E402


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return None


def ollama_digest(model):
    try:
        tags = _get(OLLAMA + "/api/tags")["models"]
        m = next((t for t in tags if t["name"] == model or t["model"] == model), None)
        return m["digest"] if m else None
    except Exception:
        return None


def ollama_version():
    try:
        return _get(OLLAMA + "/api/version")["version"]
    except Exception:
        return None


def eval_meta(model):
    return {"code_commit": git_commit(), "scorer": SCORER_VERSION, "ollama_model": model,
            "ollama_digest": ollama_digest(model), "ollama_version": ollama_version(),
            "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}",
            "decoding": "temperature 0, seed 42, num_ctx 8192"}


def hf_sha(kind, repo):
    try:
        return _get(f"https://huggingface.co/api/{kind}/{repo}")["sha"]
    except Exception:
        return None


if __name__ == "__main__":
    runs = {}
    for name, info, lora, gguf, base in (
            ("qwen v3", "results/qwen_v3/run_info.json", "foqunty/fitkoc-qwen-lora", "foqunty/fitkoc-qwen-gguf",
             "unsloth/Qwen3-4B-Instruct-2507"),
            ("llama", "results/llama/run_info.json", "foqunty/fitkoc-llama-lora", "foqunty/fitkoc-llama-gguf",
             "unsloth/Llama-3.2-3B-Instruct")):
        runs[name] = {
            "training": json.loads((ROOT / info).read_text(encoding="utf-8")),
            "method": "QLoRA (4-bit base) with Unsloth on Colab, SFT, loss only on assistant turns, no packing, "
                      "empty <think> block removed (Qwen)",
            "lora_repo_revision": hf_sha("models", lora), "gguf_repo_revision": hf_sha("models", gguf),
            "base_model_revision_now": hf_sha("models", base),
            "note": "revisions read on the date below; the training notebook of v1-v3 did not record the base/data "
                    "revision at training time (the v4 notebook does)",
        }
    out = {
        "read_at": __import__("datetime").date.today().isoformat(),
        "code_commit": git_commit(),
        "dataset_revision": hf_sha("datasets", "foqunty/fitkoc-tool-calling-tr"),
        "runs": runs,
        "ollama_models": {m: ollama_digest(m) for m in (
            "hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M", "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M",
            "hf.co/foqunty/fitkoc-llama-gguf:Q4_K_M", "llama3.2:3b")},
        "ollama_version": ollama_version(),
    }
    (ROOT / "results" / "run_metadata.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
