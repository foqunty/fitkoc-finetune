"""Regression tests for the tool-call scorer (standard library only).

    python3 -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_toolcall as E  # noqa: E402

TOOLS = json.loads((ROOT / "data" / "tools.json").read_text(encoding="utf-8"))
TI = {t["function"]["name"]: t["function"] for t in TOOLS}


def call(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def gold_call(name, args):
    return {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


GREETING = {"role": "assistant", "content": "Selam kral, nasıl yardımcı olabilirim?"}
GREETING_CTX = [{"role": "user", "content": "selam"}]


class SchemaRanges(unittest.TestCase):
    def test_nine_days_is_a_schema_error(self):  # bug 2 of the review: gun_sayisi=9 passed
        calls, err = E.parse_output(call("antrenman_programi_olustur", {"gun_sayisi": 9}), TI)
        self.assertEqual(err, "sema_disi_arguman")
        self.assertIn("aralik:gun_sayisi", E.schema_errors("antrenman_programi_olustur", {"gun_sayisi": 9}, TI))

    def test_ranges_on_other_fields(self):
        self.assertEqual(E.schema_errors("beslenme_plani_olustur", {"gunluk_kalori": 600}, TI), ["aralik:gunluk_kalori"])
        self.assertEqual(E.schema_errors("antrenman_programi_olustur", {"gun_sayisi": 3, "seans_dakika": 5}, TI),
                         ["aralik:seans_dakika"])
        self.assertEqual(E.schema_errors("antrenman_programi_olustur", {"gun_sayisi": 0}, TI), ["aralik:gun_sayisi"])

    def test_valid_edges_pass(self):
        self.assertEqual(E.schema_errors("antrenman_programi_olustur", {"gun_sayisi": 7}, TI), [])
        self.assertEqual(E.schema_errors("antrenman_programi_olustur", {"gun_sayisi": 1}, TI), [])

    def test_array_items(self):
        self.assertEqual(E.schema_errors("beslenme_plani_olustur", {"gunluk_kalori": 2000, "haric_tut": [3]}, TI),
                         ["tip:haric_tut[]"])

    def test_nine_days_counts_as_format_error_not_right_tool(self):
        r = E.score_turn(gold_call("antrenman_programi_olustur", {"gun_sayisi": 3}),
                         call("antrenman_programi_olustur", {"gun_sayisi": 9}), TI)
        self.assertFalse(r["tool_dogru"])
        self.assertEqual(r["format_hatasi"], "sema_disi_arguman")


class TextAnswers(unittest.TestCase):
    def test_off_topic_answer_is_not_counted_as_correct(self):  # bug 1 of the review
        r = E.score_turn(GREETING, "Satrançta at L şeklinde gider.", TI, GREETING_CTX)
        s = E.summarize([r])
        self.assertTrue(r["arac_cagirmadi"])          # it did not call a tool ...
        self.assertNotIn("dogru_metin_cevap_%", s)     # ... the old "correct text answer" metric is gone
        self.assertIsNone(s["metin_uygun_%"])          # ... and nothing calls it fitting without a person
        self.assertEqual(s["metin_incelenen"], "0/1")

    def test_human_review_decides(self):
        r = E.score_turn(GREETING, "Satrançta at L şeklinde gider.", TI, GREETING_CTX)
        self.assertEqual(E.summarize([r], review={0: False})["metin_uygun_%"], 0.0)
        self.assertEqual(E.summarize([r], review={0: True})["metin_uygun_%"], 100.0)

    def test_review_rows_and_load(self):
        import tempfile, csv
        turns = [(GREETING_CTX, GREETING)]
        outs = ["Satrançta at L şeklinde gider."]
        rows = E.review_rows(turns, outs, [E.score_turn(GREETING, outs[0], TI, GREETING_CTX)])
        self.assertEqual(rows[0]["kullanici"], "selam")
        rows[0]["uygun"] = "h"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.assertEqual(E.load_review(f.name), {0: False})
        # a sheet saved by Excel/Numbers with a BOM reads the same
        with open(f.name, "w", newline="", encoding="utf-8-sig") as g:
            w = csv.DictWriter(g, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.assertEqual(E.load_review(g.name), {0: False})

    def test_follow_up_question(self):
        gold = {"role": "assistant", "content": "Haftada kaç gün gidebilirsin?"}
        self.assertTrue(E.score_turn(gold, "Kaç gün ayırabilirsin kanka?", TI)["takip_sorusu"])
        self.assertFalse(E.score_turn(gold, "Tamam kanka.", TI)["takip_sorusu"])


class InventedArguments(unittest.TestCase):
    CTX = [{"role": "user", "content": "Program ve diyet yazar mısın? Haftanın 5 günü boşum."}]

    def test_made_up_body_data_is_flagged(self):
        out = call("kalori_hesapla", {"cinsiyet": "erkek", "yas": 25, "boy_cm": 180, "kilo_kg": 70,
                                      "aktivite": "orta", "hedef": "koru"})
        r = E.score_turn({"role": "assistant", "content": "Yaşın, boyun, kilon?"}, out, TI, self.CTX)
        self.assertEqual(sorted(r["uydurma"]), ["kalori_hesapla:boy_cm=180", "kalori_hesapla:kilo_kg=70",
                                                "kalori_hesapla:yas=25"])

    def test_given_values_are_not_flagged(self):
        ctx = [{"role": "user", "content": "Erkeğim, 19 yaşındayım 1,78 boyundayım 85 kiloyum, haftada 3 gün"}]
        args = {"cinsiyet": "erkek", "yas": 19, "boy_cm": 178, "kilo_kg": 85, "aktivite": "orta", "hedef": "kilo_al"}
        self.assertEqual(E.invented_args("kalori_hesapla", args, ctx, TI), [])

    def test_calories_from_tool_result_and_days_by_name(self):
        ctx = [{"role": "user", "content": "salı ve cuma gidebilirim, bir saat"},
               {"role": "tool", "content": json.dumps({"gunluk_kalori": 2347})}]
        self.assertEqual(E.invented_args("beslenme_plani_olustur", {"gunluk_kalori": 2350}, ctx, TI), [])
        self.assertEqual(E.invented_args("antrenman_programi_olustur",
                                         {"gun_sayisi": 2, "seans_dakika": 60, "gunler": ["salı", "cuma"]}, ctx, TI), [])
        self.assertEqual(E.invented_args("antrenman_programi_olustur", {"gun_sayisi": 2, "gunler": ["pazartesi"]}, ctx, TI),
                         ["gunler:pazartesi"])

    def test_cumartesi_is_not_cuma(self):
        self.assertEqual(E.context_numbers([{"role": "user", "content": "salı ve cumartesi"}]) & {2.0, 3.0}, {2.0})

    def test_summary_counts(self):
        out = call("antrenman_programi_olustur", {"gun_sayisi": 4})
        r = E.score_turn(gold_call("antrenman_programi_olustur", {"gun_sayisi": 5}), out, TI, self.CTX)
        s = E.summarize([r])
        self.assertEqual((s["modelin_cagri_yaptigi_turn"], s["uydurma_arguman"]), (1, 1))


class LenientArguments(unittest.TestCase):
    def test_missing_optional_field_is_not_an_error(self):
        gold = gold_call("antrenman_programi_olustur", {"gun_sayisi": 3, "ortam": "salon"})
        r = E.score_turn(gold, call("antrenman_programi_olustur", {"gun_sayisi": 3}), TI)
        self.assertFalse(r["arguman_dogru"])
        self.assertTrue(r["arguman_esnek"])

    def test_wrong_value_is_still_wrong(self):
        gold = gold_call("antrenman_programi_olustur", {"gun_sayisi": 3, "ortam": "salon"})
        r = E.score_turn(gold, call("antrenman_programi_olustur", {"gun_sayisi": 3, "ortam": "ev"}), TI)
        self.assertFalse(r["arguman_esnek"])


class ResultCarriedToAnswer(unittest.TestCase):
    CTX = [{"role": "user", "content": "erkek 25 180 80 orta kilo ver"},
           gold_call("kalori_hesapla", {"cinsiyet": "erkek", "yas": 25, "boy_cm": 180, "kilo_kg": 80,
                                        "aktivite": "orta", "hedef": "kilo_ver"}),
           {"role": "tool", "content": json.dumps({"gunluk_kalori": 2300, "protein_g": 128, "karbonhidrat_g": 303, "yag_g": 64})}]
    GOLD = {"role": "assistant", "content": "Günde 2300 kalori, 128 g protein."}

    def test_numbers_present(self):
        r = E.score_turn(self.GOLD, "Günlük 2.300 kcal ve 128 g protein al kanka.", TI, self.CTX)
        self.assertTrue(r["sonuc_aktarma"])

    def test_numbers_changed(self):
        r = E.score_turn(self.GOLD, "Günlük 2500 kcal ve 150 g protein al kanka.", TI, self.CTX)
        self.assertFalse(r["sonuc_aktarma"])

    def test_not_measured_on_other_turns(self):
        r = E.score_turn(GREETING, "Selam!", TI, GREETING_CTX)
        self.assertNotIn("sonuc_aktarma", r)


class OldSelfTest(unittest.TestCase):
    def test_v1_cases_keep_their_tool_and_argument_scores(self):
        gold = gold_call("antrenman_programi_olustur", {"gun_sayisi": 3, "ortam": "salon"})
        txt = {"role": "assistant", "content": "Selam kral"}
        cases = [
            (gold, call("antrenman_programi_olustur", {"gun_sayisi": 3, "ortam": "salon"})),
            (gold, call("antrenman_programi_olustur", {"gun_sayisi": 4})),
            (gold, '{"name": "antrenman_programi_olustur", "parameters": {"gun_sayisi": "3", "ortam": "salon"}}'),
            (gold, "Kaç gün gidebilirsin kanka?"),
            (gold, '<tool_call>\n{"name": "antrenman_programi_olustur", "arguments": {"gun_sayisi": 3,\n</tool_call>'),
            (txt, "Selam kanka, nasılsın?"),
            (txt, call("egzersiz_ara", {"kas_grubu": "gogus"})),
            (txt, call("uydurma_tool", {})),
        ]
        s = E.summarize([E.score_turn(g, o, TI) for g, o in cases])
        self.assertEqual((s["tool_dogru_%"], s["arguman_%"], s["kacan_cagri"]), (40.0, 20.0, 1))
        self.assertEqual((s["gereksiz_cagri"], s["format_hatasi"]), (1, 3))


if __name__ == "__main__":
    unittest.main()
