#!/usr/bin/env python3
"""
hf_model_card/qwen/README.md = the card's YAML header + this repo's README.md, with relative links
pointing to GitHub (images to raw.githubusercontent.com), so the Hugging Face card says the same thing.

  python3 scripts/make_hf_card.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARD = ROOT / "hf_model_card" / "qwen" / "README.md"
BLOB = "https://github.com/foqunty/fitkoc-finetune/blob/main/"
RAW = "https://raw.githubusercontent.com/foqunty/fitkoc-finetune/main/"


def absolute(md):
    def fix(m):
        bang, text, url = m.group(1), m.group(2), m.group(3)
        if re.match(r"(https?:|#|mailto:)", url):
            return m.group(0)
        return f"{bang}[{text}]({(RAW if bang else BLOB) + url})"
    return re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", fix, md)


if __name__ == "__main__":
    old = CARD.read_text(encoding="utf-8")
    header = old[:old.index("\n---\n", 4) + 5]
    CARD.write_text(header + "\n" + absolute((ROOT / "README.md").read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {CARD.relative_to(ROOT)}")
