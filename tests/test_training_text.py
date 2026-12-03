"""Training-text tests: empty <think> block, token mask, leakage, v4 split.

The <think>/mask tests need jinja2 and tokenizers (skipped otherwise):
    pip install jinja2 tokenizers
    python -m unittest discover -s tests -v
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_training_data as C  # noqa: E402

HAS_JINJA = importlib.util.find_spec("jinja2") is not None
HAS_TOK = importlib.util.find_spec("tokenizers") is not None
TRAIN = C.read("sentetik.jsonl")


@unittest.skipUnless(HAS_JINJA, "needs jinja2")
class ThinkBlock(unittest.TestCase):
    def test_raw_template_adds_empty_think_block(self):
        # this is why v1/v2 called tools on greetings: the block is in the raw template output
        self.assertIn(C.THINK, C.render_training_text(TRAIN[0], strip_think=False))

    def test_no_training_text_contains_think(self):
        bad = [c["id"] for c in TRAIN if "<think>" in C.render_training_text(c)]
        self.assertEqual(bad, [])

    def test_training_text_matches_inference_prompt(self):
        # the app renders the prompt with backend llm.render_qwen / eval_ollama.render_qwen; the context
        # part of the training text must be the same characters
        import eval_ollama as O
        conv = next(c for c in TRAIN if any(m.get("tool_calls") for m in c["messages"]))
        text = C.render_training_text(conv)
        last_user = max(i for i, m in enumerate(conv["messages"]) if m["role"] == "user")
        prompt = O.render_qwen(conv["messages"][:last_user + 1], conv["tools"])
        self.assertTrue(text.startswith(prompt), "training text and inference prompt differ")


@unittest.skipUnless(HAS_JINJA and HAS_TOK, "needs jinja2 + tokenizers")
class TokenMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.tok = C.load_tokenizer()
        except Exception as e:  # no tokenizer file and no network
            raise unittest.SkipTest(f"tokenizer not available: {e}")

    def test_only_assistant_turns_are_trained(self):
        for conv in TRAIN[:40]:
            text = C.render_training_text(conv)
            spans, n, total = C.trained_spans(text, self.tok)
            trained = "".join(text[a:b] for a, b in spans)
            for marker in ("<tools>", "# Tools", "<tool_response>", "<|im_start|>user", "<|im_start|>system"):
                self.assertNotIn(marker, trained, conv["id"])
            for m in conv["messages"]:
                if m["role"] == "assistant" and m.get("content"):
                    self.assertIn(m["content"].strip()[:40], trained, conv["id"])
            self.assertLess(n, total)


class Leakage(unittest.TestCase):
    def test_test_set_is_not_a_copy_of_training_data(self):
        r = C.leakage(TRAIN, C.read("sohbetler.jsonl"))
        self.assertLess(r["max_jaccard"], 0.5)
        self.assertEqual(r["ayni_uzun_mesaj_iceren"], 0)

    def test_scenarios_are_not_copies(self):
        self.assertLess(C.leakage(TRAIN, C.read("eval_senaryolar.jsonl"))["max_jaccard"], 0.8)

    def test_v4_split_is_disjoint_and_complete(self):
        s = C.make_split(TRAIN)
        self.assertFalse(set(s["val_ids"]) & set(s["train_ids"]))
        self.assertEqual(len(s["val_ids"]) + len(s["train_ids"]), len(TRAIN))
        self.assertEqual(s, C.make_split(TRAIN))  # stable


if __name__ == "__main__":
    unittest.main()
