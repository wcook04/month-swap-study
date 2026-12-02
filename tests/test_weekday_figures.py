"""Verify that the paper's small reader tables retain their source comparisons."""

import csv
from collections import Counter
from pathlib import Path
from unittest import TestCase


RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_table(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class WeekdayFigureTest(TestCase):
    def test_month_disagreements_count_distinct_natural_targets(self):
        groups = read_table("month-conflict-groups.csv")
        readouts = read_table("context-conflicts.csv")
        counts = Counter((r["model"], r["target"], r["question"], r["agrees_with"]) for r in readouts)
        self.assertEqual(len(groups), 8)
        for group in groups:
            key = group["model"], group["target"], group["question"]
            self.assertNotEqual(group["natural_full_name_answer"], group["natural_abbreviation_answer"])
            self.assertEqual(int(group["swap_readouts"]), 6)
            for field, label in (("donor_wins", "donor"), ("recipient_wins", "recipient"), ("neither", "neither")):
                self.assertEqual(int(group[field]), counts[*key, label])

    def test_diagnostic_lookup_has_one_prediction_per_color(self):
        diagnostic = read_table("weekday-row-predictions.csv")
        self.assertEqual(len(diagnostic), 128)
        for row in diagnostic:
            predictions = {row[role + "_color"]: role for role in ("target", "source", "recipient_row", "donor_row")}
            self.assertEqual(len(predictions), 4)
            self.assertEqual(row["answer_matches"], predictions.get(row["color"], "other"))

    def test_cache_agreement_includes_natural_errors_and_both_directions(self):
        paired = read_table("weekday-cache-readouts.csv")
        self.assertEqual(len(paired), 192)
        late = [r for r in paired if r["question"] in ("post_c", "post_d")]
        self.assertEqual(len(late), 96)
        self.assertEqual(sum(r["matches_natural_before"] == "True" for r in late), 87)
        self.assertTrue(all(r["matches_natural_after"] == "True" for r in late))
        self.assertEqual(sum(r["repaired_token"] == r["target_answer"] for r in late), 60)
        eligible = [r for r in late if r["clean_eligible"] == "True"]
        patterns = Counter((r["target_early_only_correct"], r["target_late_only_correct"]) for r in eligible)
        self.assertEqual(patterns, {("False", "True"): 30, ("True", "True"): 5, ("False", "False"): 5})
        self.assertTrue(all(float(r["change_in_margin"]) > 0 for r in eligible))
