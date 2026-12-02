"""Check the full-panel counts and the rank bounds used by the mask test."""

import csv
from collections import Counter
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from competitor_controls import archived_full_ranks, archived_top5


class CompetitorControlsTest(TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "results" / "competitor-controls.csv").open(newline="") as source:
            cls.rows = list(csv.DictReader(source))

    def test_holiday_fitted_loss_panel(self):
        fitted = [r for r in self.rows if r["arm"] == "fitted"]
        self.assertEqual(len(fitted), 48)
        losses = [r for r in fitted if r["fitted_loss"] == "True"]
        self.assertEqual(len(losses), 7)
        self.assertEqual(Counter((r["target_rank_lo"], r["target_month_rank_lo"],
                                  r["masked_target_rank_lo"]) for r in losses),
                         {("2", "1", "1"): 6, ("2", "311", "2"): 1})
        self.assertEqual([r["greedy_output"].strip() for r in losses if r["masked_rank_one"] == "False"],
                         ["Independence"])

    def test_successor_clean_controls_and_all_nonzero_doses(self):
        for panel, expected in (("final_token_late_dose", (69, 65, 6, 39, 78, 5)),
                                ("whole_query_uniform", (65, 73, 23, 32, 75, 12))):
            with self.subTest(panel=panel):
                rows = [r for r in self.rows if r["panel"] == panel]
                for arm, hit in (("clean_source", "greedy_source_hit"), ("clean_target", "greedy_target_hit")):
                    clean = [r for r in rows if r["arm"] == arm]
                    self.assertEqual(len(clean), 12)
                    self.assertTrue(all(r[hit] == "True" for r in clean))
                zero = [r for r in rows if r["setting"] == "0.0"]
                self.assertEqual(len(zero), 12)
                self.assertEqual(sum(r["greedy_source_hit"] == "True" for r in zero), expected[-1])
                edited = [r for r in rows if r["setting"] and float(r["setting"]) > 0]
                self.assertEqual(len(edited), 144)
                self.assertTrue(all(r["greedy_target_hit"] == "False" for r in edited))
                echoes = [r for r in edited if r["greedy_is_target_month"] == "True"]
                self.assertEqual((len(echoes), sum(r["greedy_source_hit"] == "True" for r in edited),
                                  sum(r["masked_rank_one"] == "True" for r in edited),
                                  sum(r["masked_winner_is_source_answer"] == "True" for r in echoes),
                                  sum(r["target_rank_hi"] == "" for r in edited)), expected[:-1])

    def test_rounded_top5_tie_and_censoring_do_not_create_a_winner(self):
        top = [{"id": i, "text": str(i), "probability": p}
               for i, p in enumerate((0.3, 0.2, 0.2, 0.1, 0.05))]
        tied = archived_top5({"first_token_top5": top}, answer_id=2, source_id=1, month_id=0)
        self.assertEqual((tied["masked_target_rank_lo"], tied["masked_target_rank_hi"]), (1, 2))
        self.assertEqual((tied["masked_winner"], tied["masked_rank_one"]), ("", ""))
        hidden = archived_top5({"first_token_top5": top}, answer_id=8, source_id=1, month_id=4)
        self.assertEqual((hidden["masked_target_rank_lo"], hidden["masked_target_rank_hi"]), (5, ""))

    def test_exact_tied_rank_is_unchanged_by_mask(self):
        row = {"target_answer_rank": 2, "target_month_rank": 2,
               "month_minus_answer_logit": 0, "greedy_text": " another token"}
        self.assertEqual(archived_full_ranks(row, "April")["masked_target_rank_lo"], 2)
        row["target_month_rank"] = 1
        self.assertEqual(archived_full_ranks(row, "April")["masked_target_rank_lo"], 1)
