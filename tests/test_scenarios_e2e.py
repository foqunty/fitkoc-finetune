"""End-to-end scoring: "ran and wrote text" vs "request met" (standard library only).

The three regression cases are real v3 runs (results/scenarios/qwen3-4b-fitkoc.json):
kal-tam-2 sends aktivite=orta although the user said "haftada 1-2 gün yürüyorum" (az);
bes-tam-1 / bes-tam-2 ask for 2100 / 2900 kcal, the tool returns a plan of about 2450 kcal
and the answer does not say so. All three ran fine, none met the request.
"""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_scenarios as S  # noqa: E402
import eval_toolcall as E  # noqa: E402

CONVS = {c["id"]: c for c in S.load_convs()}
V3 = {r["id"]: r for r in json.loads((ROOT / "results" / "scenarios" / "qwen3-4b-fitkoc.json").read_text(encoding="utf-8"))["rows"]}


def metrics(scenario_id, e2e):
    ctx, gold = E.build_turns(CONVS[scenario_id])[-1]
    return S.e2e_metrics(copy.deepcopy(e2e), ctx, gold)


class RequestMet(unittest.TestCase):
    def test_kal_tam_2_wrong_activity_is_not_met(self):
        m = metrics("kal-tam-2", V3["kal-tam-2"]["e2e"])
        self.assertTrue(m["calisti_ve_metin"])     # tool ran, numbers copied correctly ...
        self.assertFalse(m["istek_karsilandi"])    # ... but for the wrong input
        self.assertIn("aktivite=orta (istenen az)", " ".join(m["karsilanmama_nedeni"]))

    def test_bes_tam_1_calorie_gap_not_said_is_not_met(self):
        m = metrics("bes-tam-1", V3["bes-tam-1"]["e2e"])
        self.assertEqual((m["results"][0]["hedef_kalori"], m["results"][0]["yaklasik_kalori"]), (2100, 2450))
        self.assertTrue(m["calisti_ve_metin"])
        self.assertFalse(m["kalori_farki_soylendi"])
        self.assertFalse(m["istek_karsilandi"])

    def test_bes_tam_2_calorie_gap_not_said_is_not_met(self):
        m = metrics("bes-tam-2", V3["bes-tam-2"]["e2e"])
        self.assertEqual((m["results"][0]["hedef_kalori"], m["results"][0]["yaklasik_kalori"]), (2900, 2450))
        self.assertFalse(m["istek_karsilandi"])
        self.assertEqual(m["karsilanmama_nedeni"], ["kalori farki soylenmedi"])

    def test_same_run_with_the_gap_mentioned_is_met(self):
        e2e = copy.deepcopy(V3["bes-tam-1"]["e2e"])
        e2e["final"] = "Bu plan yaklaşık 2450 kcal, hedefin 2100; porsiyonları biraz küçült kanka.\n" + e2e["final"]
        self.assertTrue(metrics("bes-tam-1", e2e)["istek_karsilandi"])

    def test_kal_tam_1_is_met(self):
        m = metrics("kal-tam-1", V3["kal-tam-1"]["e2e"])
        self.assertTrue(m["calisti_ve_metin"] and m["istek_karsilandi"])

    def test_dropped_user_argument_is_not_met(self):  # egz-tam-2: "yeni başladım" -> seviye=baslangic left out
        m = metrics("egz-tam-2", V3["egz-tam-2"]["e2e"])
        self.assertFalse(m["istek_karsilandi"])

    def test_no_call_is_neither(self):
        m = metrics("ant-opsiyon", V3["ant-opsiyon"]["e2e"])
        self.assertFalse(m["calisti_ve_metin"] or m["istek_karsilandi"])


class AsksForMissingInfo(unittest.TestCase):
    def test_request_without_question_mark_counts(self):
        self.assertTrue(E.asks_for_info("Kilonu, yaşını ve günlük kalori hedefini yaz, kanka."))
        self.assertTrue(E.asks_for_info("Şu bilgileri paylaşmanı istiyorum: boy, kilo"))
        self.assertTrue(E.asks_for_info("Kilonu ve boyunu söylersen hesaplayabilirim."))
        self.assertFalse(E.asks_for_info("Al kanka, 3 günlük programın hazır."))
        self.assertFalse(E.asks_for_info("Kilo vermek istiyorsan bu plan iyi."))

    def test_question_must_be_about_a_missing_field(self):
        # kal-eksik-2: sex, age and goal are given; height, weight and activity are missing
        missing = CONVS["kal-eksik-2"]["eksik_alanlar"]
        self.assertTrue(E.asks_for_missing("Boyun ve kilon kaç kral?", missing))
        self.assertFalse(E.asks_for_missing("Kaç yaşındasın kral?", missing))  # age was already given

    def test_v3_scenarios_six_of_eight(self):
        rows = S.score_rows(copy.deepcopy(list(V3.values())), list(CONVS.values()))
        asked = {r["id"]: r["score"]["eksik_bilgi_istendi"] for r in rows if "eksik_bilgi_istendi" in r["score"]}
        self.assertEqual(sum(asked.values()), 6)
        self.assertEqual({k for k, v in asked.items() if not v}, {"ant-eksik-2", "kal-eksik-2"})  # the two early calls


class MisleadingFinalAnswers(unittest.TestCase):
    """An outside review kept the real tool call and result of a saved run and changed only the final
    answer. Scorer v2.1 counted all three as "request met"; v2.2 rejects them."""

    def with_final(self, scenario_id, final):
        e2e = copy.deepcopy(V3[scenario_id]["e2e"])
        e2e["final"] = final
        return metrics(scenario_id, e2e)

    def test_off_topic_answer_after_exercise_search(self):
        m = self.with_final("egz-tam-1", "Satrançta at L şeklinde gider.")
        self.assertFalse(m["istek_karsilandi"])
        self.assertFalse(m["icerik_aktarma"])

    def test_swapped_units(self):  # the tool said 2350 kcal and 134 g protein
        m = self.with_final("kal-tam-1", "Günde 134 kalori ve 2350 gram protein.")
        self.assertFalse(m["sonuc_aktarma"])
        self.assertFalse(m["istek_karsilandi"])

    def test_negated_calorie_gap(self):  # target 2100, plan about 2450
        m = self.with_final("bes-tam-1", "Bu plan 2450 kalori değildir.")
        self.assertFalse(m["kalori_farki_soylendi"])
        self.assertFalse(m["istek_karsilandi"])

    def test_right_numbers_then_contradicting_advice(self):  # fourth review
        m = self.with_final("kal-tam-1", "Günde 2350 kcal ve 134 g protein çıktı. Ama sen 1500 kcal ve 30 g protein al.")
        self.assertFalse(m["sonuc_aktarma"])
        self.assertFalse(m["istek_karsilandi"])
        self.assertEqual(E.other_values("2350 kcal, 134 g protein; 2.300-2.400 kalori arası da olur, protein 130 g", 2350, 134), [])

    def test_right_answers_still_pass(self):
        self.assertTrue(self.with_final("kal-tam-1", "Günde 2.350 kcal, protein 134 g kanka.")["istek_karsilandi"])
        self.assertTrue(self.with_final("egz-tam-1", V3["egz-tam-1"]["e2e"]["final"])["icerik_aktarma"])
        gap = "Bu plan yaklaşık 2450 kalori, hedefin 2100; porsiyonları biraz küçült."
        self.assertTrue(self.with_final("bes-tam-1", gap + "\n" + V3["bes-tam-1"]["e2e"]["final"])["kalori_farki_soylendi"])
        self.assertTrue(self.with_final("bes-tam-1", "Plan 2450 kcal, yani hedefinden 350 kalori fazla.")["kalori_farki_soylendi"])


if __name__ == "__main__":
    unittest.main()
