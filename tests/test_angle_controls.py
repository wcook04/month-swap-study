"""Check denominators, per-prompt comparisons and held-angle predictions in the control tables."""

import csv
from collections import Counter, defaultdict
from math import cos, radians, sin
from pathlib import Path
from statistics import mean
from unittest import TestCase


ROOT = Path(__file__).resolve().parents[1]


def read_table(name):
    with (ROOT / "results" / name).open(newline="") as source:
        return list(csv.DictReader(source))


class AngleControlsTest(TestCase):
    def test_transitions_and_equal_length_arms_use_the_same_settings(self):
        rows = read_table("final-edit-controls.csv")
        self.assertEqual(len(rows), 48)
        self.assertEqual(Counter((r["omitted"], r["fitted"]) for r in rows), {
            ("both", "both"): 13, ("both", "number_only"): 7, ("holiday_only", "holiday_only"): 6,
            ("number_only", "number_only"): 19, ("number_only", "neither"): 3})
        losses = [r for r in rows if (r["omitted"], r["fitted"]) == ("both", "number_only")]
        for label, expected in (("both", 24), ("number_only", 53), ("holiday_only", 3), ("neither", 4)):
            self.assertEqual(sum(int(r[f"grid_{label}_of_12"]) for r in losses), expected)
        self.assertEqual(sum(int(r["perpendicular_both_of_2"]) for r in losses), 5)
        self.assertEqual(sorted(int(r["off_plane_both_of_4"]) for r in losses), [1, 3, 4, 4, 4, 4, 4])
        self.assertEqual(Counter(r["half_gain_fitted"] for r in losses), {"both": 5, "number_only": 1, "": 1})

    def test_conditional_and_unconditional_rewording_denominators(self):
        all_seven = [r for r in read_table("final-edit-controls.csv")
                     if (r["omitted"], r["fitted"]) == ("both", "number_only")]
        names = ("starting_main", "counting_major")
        matched = [r for r in all_seven if all(
            (r[f"{w}_omitted"], r[f"{w}_fitted"]) == ("both", "number_only") for w in names)]
        self.assertEqual((len(all_seven), len(matched)), (7, 5))
        for rows, arm, expected in ((all_seven, "chosen", (5, 6, 4)), (all_seven, "mirror", (0, 1, 0)),
                                    (matched, "chosen", (4, 4, 3)), (matched, "mirror", (0, 1, 0))):
            sets = [{i for i, r in enumerate(rows) if r[f"{w}_{arm}"] == "both"} for w in names]
            self.assertEqual((len(sets[0]), len(sets[1]), len(sets[0] & sets[1])), expected)

    def test_cross_angle_prediction_reconstructs_from_four_fit_points(self):
        curves = defaultdict(dict)
        for r in read_table("angle-margin-predictions.csv"):
            key = (r["model"], r["swap"], r["background_mask"], r["gain"], r["question"])
            angle = int(r["angle_deg"])
            self.assertNotIn(angle, curves[key])
            curves[key][angle] = r
        self.assertEqual(len(curves), 96)
        errors = defaultdict(Counter)
        for key, points in curves.items():
            self.assertEqual(set(points), set(range(0, 360, 30)))
            train = {a: float(r["month_minus_answer_logit"]) for a, r in points.items() if r["subset"] == "fit"}
            self.assertEqual(set(train), {0, 90, 180, 270})
            center = mean(train.values())
            # Orthogonal Fourier coefficients on the four cardinal angles.
            x = 2 * mean(y * cos(radians(a)) for a, y in train.items())
            y = 2 * mean(v * sin(radians(a)) for a, v in train.items())
            for angle, row in points.items():
                predicted = center + x * cos(radians(angle)) + y * sin(radians(angle))
                self.assertAlmostEqual(float(row["harmonic_prediction"]), predicted, places=8)
                self.assertAlmostEqual(float(row["constant_prediction"]), center, places=12)
                if angle not in train:
                    self.assertEqual(row["subset"], "test")
                    observed = float(row["month_minus_answer_logit"])
                    errors[key[-1]].update({"n": 1, "harmonic": (predicted - observed) ** 2,
                                            "constant": (center - observed) ** 2})
        for task, fraction in (("number", .9837342367), ("holiday", .9849785829)):
            self.assertEqual(errors[task]["n"], 384)
            self.assertAlmostEqual(1 - errors[task]["harmonic"] / errors[task]["constant"], fraction)
