"""Verify the four outcomes of each archived cross-format transfer."""

from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from transfer_failures import ARM, FIELD_NAMES, archive_rows, render, row_key, transfer_rows


class TransferFailuresTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = archive_rows()
        cls.rows = list(transfer_rows(cls.archive))

    def test_table_preserves_observed_and_clean_token_identities(self):
        self.assertEqual(len(self.rows), 48)
        self.assertEqual(render(self.rows), (ROOT / "results" / "transfer-failures.csv").read_bytes())
        archive = {row_key(r): r for r in self.archive}
        for r in self.rows:
            model, context, source, target = (r[k] for k in ("model", "recipient_format", "source", "target"))
            for question, label in FIELD_NAMES.items():
                observed = archive[model, context, source, target, ARM, question]
                clean = archive[model, context, target, source, "source", question]
                self.assertEqual(r[f"{label}_winner"], observed["winner"])
                self.assertEqual(r[f"{label}_winner_id"], int(observed["winner_id"]))
                self.assertEqual(r[f"{label}_designated_target_id"], int(observed["target_answer_id"]))
                self.assertEqual(r[f"{label}_clean_target_winner"], clean["winner"])
                self.assertEqual(r[f"{label}_clean_target_winner_id"], int(clean["winner_id"]))
                self.assertEqual(r[f"{label}_target_rank"], int(observed["target_rank"]))
                self.assertEqual(r[f"{label}_target_deficit"], -float(observed["target_minus_winner_logit"]))

    def test_clean_eligible_rank_counts_and_margin_recovery(self):
        expected = {"name": (48, 0, .9592), "number": (30, 6, .9434),
                    "holiday": (18, 6, .9884), "successor": (33, 5, .9679)}
        for label, (first, second, recovery) in expected.items():
            with self.subTest(branch=label):
                eligible = [r for r in self.rows if r[f"{label}_clean_eligible"]]
                self.assertEqual(Counter(r[f"{label}_target_rank"] for r in eligible), Counter({1: first, 2: second}))
                self.assertTrue(all(r[f"{label}_target_minus_source"] > 0 for r in eligible))
                self.assertAlmostEqual(mean(r[f"{label}_margin_recovery"] for r in eligible), recovery, places=4)

    def test_discordant_successors_have_two_kinds_of_winners(self):
        misses = [r for r in self.rows if r["successor_clean_eligible"] and r["successor_target_rank"] == 2]
        self.assertEqual(len(misses), 5)
        self.assertTrue(all(r["name_winner_id"] == r["name_designated_target_id"] for r in misses))
        self.assertEqual(Counter(r["target"] for r in misses), {"October": 4, "February": 1})
        self.assertTrue(all(0 < r["successor_target_deficit"] < .75 for r in misses))
        echoes = [r for r in misses if r["successor_winner_id"] == r["name_designated_target_id"]]
        self.assertEqual(len(echoes), 3)
        self.assertEqual(sum(r["successor_winner"].strip() == "September" for r in misses), 2)
        self.assertEqual(sum(r["number_target_rank"] == r["holiday_target_rank"] == 2 for r in misses), 2)

    def test_october_number_pattern_depends_on_format_direction(self):
        october = [r for r in self.rows if r["target"] == "October"]
        into_full = [r for r in october if r["recipient_format"] == "full_name"]
        into_abbreviated = [r for r in october if r["recipient_format"] == "abbreviation"]
        self.assertEqual(len(into_full), 6)
        self.assertTrue(all(r["number_clean_eligible"] and r["number_target_rank"] == 2 for r in into_full))
        self.assertEqual({r["number_winner"].strip() for r in into_full}, {"eight"})
        self.assertEqual({r["number_clean_target_winner"].strip() for r in into_full}, {"ten"})
        self.assertTrue(all(not r["number_clean_eligible"] for r in into_abbreviated))
        self.assertEqual({r["number_clean_target_winner"].strip() for r in into_abbreviated}, {"eight"})
        self.assertEqual(Counter(r["number_winner"].strip() for r in into_abbreviated), {"ten": 5, "eleven": 1})
