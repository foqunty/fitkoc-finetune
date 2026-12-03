"""Tool code: parity with the training data, and diet restrictions (standard library only)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fitkoc_tools as T  # noqa: E402


def training_calls():
    """(name, arguments, recorded result) for every tool call in the training data (data/sentetik.jsonl)."""
    out = []
    for line in (ROOT / "data" / "sentetik.jsonl").read_text(encoding="utf-8").splitlines():
        msgs = json.loads(line)["messages"]
        for i, m in enumerate(msgs):
            calls = m.get("tool_calls") or []
            results = [x for x in msgs[i + 1:i + 1 + len(calls)] if x["role"] == "tool"]
            for c, r in zip(calls, results):
                f = c["function"]
                args = f["arguments"] if isinstance(f["arguments"], dict) else json.loads(f["arguments"])
                out.append((f["name"], args, json.loads(r["content"])))
    return out


def all_text(result):
    return " ".join(result["ogunler"].values())


class Parity(unittest.TestCase):
    def test_every_training_call_gives_the_recorded_result(self):
        calls = training_calls()
        self.assertEqual(len(calls), 217)
        diff = [(n, a) for n, a, r in calls if T.calistir(n, a) != r]
        self.assertEqual(diff, [])


class DietRestrictions(unittest.TestCase):
    def assert_clean(self, r, kisitlar):
        self.assertEqual(T.kisit_ihlalleri(all_text(r), kisitlar), [])
        self.assertNotIn("kisitlara_uygun", r)

    def test_milk_and_egg_gets_no_curd_cheese(self):  # egg -> "lorlu" used to break the milk restriction
        r = T.beslenme_plani_olustur(2450, haric_tut=["süt", "yumurta"])
        self.assertNotIn("lor", all_text(r))
        self.assertIn("tofu", r["ogunler"]["kahvalti"])
        self.assert_clean(r, ["süt", "yumurta"])

    def test_vegan_and_egg(self):
        r = T.beslenme_plani_olustur(2450, diyet_tipi="vegan", haric_tut=["yumurta"])
        self.assertNotIn("lor", all_text(r))
        self.assert_clean(r, ["vegan", "yumurta"])

    def test_vegetarian_and_egg_drops_the_omelette(self):
        r = T.beslenme_plani_olustur(1900, diyet_tipi="vejetaryen", haric_tut=["yumurta"])
        self.assertNotIn("omlet", all_text(r))
        self.assert_clean(r, ["vejetaryen", "yumurta"])

    def test_vegan_and_lactose_keeps_plant_yoghurt(self):
        r = T.beslenme_plani_olustur(2450, diyet_tipi="vegan", haric_tut=["laktoz"])
        self.assertNotIn("laktozsuz", all_text(r))
        self.assert_clean(r, ["vegan", "laktoz"])

    def test_every_combination_up_to_three_is_clean(self):
        import itertools
        keys = T.BILINEN_KISITLAR
        combos = [list(c) for n in (1, 2, 3) for c in itertools.combinations(keys, n)]
        for kcal in (1500, 2450, 3200):
            for n in (2, 3, 4, 5, 6):
                for diet in ("normal", "vejetaryen", "vegan"):
                    for excl in combos:
                        r = T.beslenme_plani_olustur(kcal, n, diet, excl)
                        k = excl + ([diet] if diet != "normal" else [])
                        with self.subTest(kcal=kcal, n=n, diet=diet, haric=excl):
                            self.assert_clean(r, k)

    def test_soy_is_a_known_restriction(self):  # vegan + soy used to give tofu with only a warning
        r = T.beslenme_plani_olustur(2450, diyet_tipi="vegan", haric_tut=["soya"])
        self.assertNotIn("tofu", all_text(r))
        self.assertNotIn("soya", all_text(r))
        self.assert_clean(r, ["vegan", "soya"])
        r = T.beslenme_plani_olustur(2450, haric_tut=["süt", "yumurta", "tofu"])  # synonym
        self.assertIn("nohut", r["ogunler"]["kahvalti"])

    def test_unknown_allergen_gets_no_menu(self):
        r = T.beslenme_plani_olustur(2450, haric_tut=["susam"])
        self.assertNotIn("ogunler", r)
        self.assertIs(r["kisitlara_uygun"], False)
        self.assertIn("susam", r["uyari"])
        self.assertIn("diyetisyen", r["uyari"])

    def test_unfixable_conflict_is_reported(self):
        ogunler, kalan = T._kisitlari_uygula({"kahvalti": "lor ve domates"}, ["süt"])
        self.assertEqual(kalan, ["kahvalti: lor (süt)"])

    def test_allowed_words_are_not_flagged(self):
        self.assertEqual(T.kisit_ihlalleri("soya sütü, bitkisel yoğurt, 150 g mercimek köftesi", ["vegan"]), [])
        self.assertEqual(T.kisit_ihlalleri("1 kâse laktozsuz yoğurt", ["laktoz"]), [])
        self.assertEqual(T.kisit_ihlalleri("1 kâse laktozsuz yoğurt", ["süt"]), [("süt", "yoğurt")])
        self.assertEqual(T.kisit_ihlalleri("dilim glutensiz ekmek", ["gluten"]), [])
        self.assertEqual(T.kisit_ihlalleri("günlük kalori", ["süt"]), [])  # "lor" inside "kalori"


if __name__ == "__main__":
    unittest.main()


class V4Data(unittest.TestCase):
    """data/sentetik_v4.jsonl (built by scripts/build_v4.py, not trained yet)."""

    def setUp(self):
        p = ROOT / "data" / "sentetik_v4.jsonl"
        if not p.exists():
            self.skipTest("run scripts/build_v4.py")
        self.rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]

    def test_plan_comes_after_the_calculation(self):
        for r in self.rows:
            msgs = r["messages"]
            kcal = None
            for i, m in enumerate(msgs):
                names = [c["function"]["name"] for c in m.get("tool_calls") or []]
                self.assertFalse("kalori_hesapla" in names and "beslenme_plani_olustur" in names, r["id"])
                if m["role"] == "tool" and m["name"] == "kalori_hesapla":
                    kcal = json.loads(m["content"])["gunluk_kalori"]
                for c in m.get("tool_calls") or []:
                    if c["function"]["name"] == "beslenme_plani_olustur" and kcal and r["id"].startswith(("08", "09")):
                        self.assertEqual(c["function"]["arguments"]["gunluk_kalori"], kcal, r["id"])

    def test_every_call_gives_the_recorded_result(self):
        for r in self.rows:
            msgs = r["messages"]
            for i, m in enumerate(msgs):
                calls = m.get("tool_calls") or []
                for c, t in zip(calls, msgs[i + 1:i + 1 + len(calls)]):
                    self.assertEqual(T.calistir(c["function"]["name"], c["function"]["arguments"]), json.loads(t["content"]), r["id"])

    def test_withheld_menu_answers_invent_nothing(self):
        for r in self.rows:
            msgs = r["messages"]
            for i, m in enumerate(msgs):
                if m["role"] == "tool" and "kisitlara_uygun" in m["content"]:
                    answer = next(x["content"] for x in msgs[i + 1:] if x["role"] == "assistant" and x.get("content"))
                    self.assertTrue(answer.startswith("Menü vermiyorum"), r["id"])
                    self.assertNotRegex(answer, r"\d+\s*(kcal|kalori|g\b)")
