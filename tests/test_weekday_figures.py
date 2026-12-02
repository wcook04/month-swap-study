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
