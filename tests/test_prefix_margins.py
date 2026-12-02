"""Check the reverse clean reference and the two donor-margin predictors."""

from math import sqrt
from pathlib import Path
from statistics import mean
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from prefix_margins import margin_errors, margin_rows, read_archive, render


class PrefixMarginsTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = read_archive(ROOT)
        cls.rows = list(margin_rows(cls.archive))

    def test_saved_table_recovers_the_clean_target_from_the_reversed_pair(self):
        self.assertEqual(len(self.rows), 72)
        self.assertEqual(render(self.rows), (ROOT / "results/prefix-margins.csv").read_bytes())
        clean = {(r["model"], r["source"], r["target"], r["question"]): r
                 for r in self.archive if r["arm"] == "source"}
        self.assertEqual(len(clean), len(self.rows))
        for r in self.rows:
            reference = clean[r["model"], r["target"], r["source"], r["question"]]
            self.assertEqual(r["clean_target_margin"], -float(reference["target_minus_source_logit"]))
            self.assertEqual(r["target_answer_id"], int(reference["source_answer_id"]))
            self.assertEqual(r["source_answer_id"], int(reference["target_answer_id"]))
            self.assertEqual(r["clean_target_winner_id"], int(reference["winner_id"]))
            self.assertAlmostEqual(r["additive_margin"] - r["remainder_margin"],
                                   r["plane_margin"] - r["source_margin"], places=6)

    def test_reverse_rows_with_inconsistent_answer_ids_are_rejected(self):
        invalid = [row.copy() for row in self.archive]
        source = next(row for row in invalid if row["arm"] == "source")
        reverse = next(row for row in invalid if row["arm"] == "source" and row["model"] == source["model"]
                       and row["source"] == source["target"] and row["target"] == source["source"]
                       and row["question"] == source["question"])
        reverse["target_answer_id"] = str(int(reverse["target_answer_id"]) + 1)
        with self.assertRaisesRegex(ValueError, "Reversed source row must reverse the answer IDs"):
            list(margin_rows(invalid))

    def test_measured_winners_and_margins_support_distinct_claims(self):
        self.assertEqual(sum(r["full_donor_winner_id"] == r["clean_target_winner_id"] for r in self.rows), 72)
        self.assertEqual(sum(r["full_donor_winner_id"] == r["target_answer_id"] for r in self.rows), 63)
        self.assertEqual(sum(r["remainder_winner_id"] == r["clean_target_winner_id"] for r in self.rows), 67)
        eligible = [r for r in self.rows if r["clean_eligible"]]
        self.assertEqual(len(eligible), 56)
        self.assertEqual(sum(r["plane_margin"] > r["source_margin"] for r in eligible), 53)
        self.assertTrue(all(r["plane_margin"] < 0 for r in eligible))
        misses = [r for r in eligible if r["remainder_winner_id"] != r["target_answer_id"]]
        self.assertEqual(len(misses), 2)
        self.assertTrue(all(r["remainder_target_rank"] == 2 and r["remainder_margin"] > 0 for r in misses))
        self.assertAlmostEqual(margin_errors(self.rows, "full_donor", "clean_target")[2], 0.106208, places=6)

    def test_additive_error_is_compared_with_remainder_alone(self):
        eligible = [r for r in self.rows if r["clean_eligible"]]
        for rows, prediction_rmse, baseline_rmse in ((self.rows, 0.495796, 0.728664), (eligible, 0.495785, 0.645357)):
            with self.subTest(n=len(rows)):
                expected = sqrt(mean((r["remainder_margin"] - r["full_donor_margin"]) ** 2 for r in rows))
                observed = margin_errors(rows, "remainder", "full_donor")[2]
                self.assertEqual(observed, expected)
                self.assertAlmostEqual(observed, baseline_rmse, places=6)
                observed = margin_errors(rows, "additive", "full_donor")[2]
                self.assertAlmostEqual(observed, prediction_rmse, places=6)
