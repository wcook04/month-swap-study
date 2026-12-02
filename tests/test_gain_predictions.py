"""Check that the radial predictions hold out the entire half-gain circle."""

from copy import deepcopy
from math import cos, radians, sin
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

from month_swap.report import load


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from gain_predictions import prediction_rows, render


class GainPredictionsTest(TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.studies = load(ROOT / "data")

    def test_saved_table_uses_only_omission_and_full_cardinals(self):
        rows = list(prediction_rows(self.studies))
        self.assertEqual(render(rows), (ROOT / "results" / "gain-predictions.csv").read_bytes())
        self.assertEqual(len(rows), 576)
        source = {
            (study["model"], case["id"], ctx["background_mask"]):
                {(p["direction"], p["gain"]): p for p in ctx["points"]}
            for study in self.studies
            for case in study["published_month_angle_sweep"]["cases"]
            for ctx in case["contexts"]
        }
        seen = set()
        for row in rows:
            key = (row["model"], row["swap"], row["background_mask"])
            angle, task = row["angle_deg"], row["question"]
            seen.add((*key, task, angle))
            inputs = source[key]
            margin = "month_minus_answer_logit"
            scores = [inputs[a, 1][task][margin] for a in (0, 90, 180, 270)]
            omitted = inputs["omitted", 0][task][margin]
            theta = radians(angle)
            predicted = omitted + 0.25 * ((scores[0] - scores[2]) * cos(theta) +
                                          (scores[1] - scores[3]) * sin(theta))
            self.assertAlmostEqual(row["predicted_half_logit_contrast"], predicted, places=8)
            self.assertEqual(row["observed_half_logit_contrast"], inputs[angle, 0.5][task][margin])
        self.assertEqual(len(seen), len(rows))

    def test_held_out_scores_cannot_change_predictions(self):
        studies = deepcopy(self.studies)
        context = studies[0]["published_month_angle_sweep"]["cases"][0]["contexts"][0]
        for point in context["points"]:
            if point["direction"] == 30:
                point["number"]["month_minus_answer_logit"] += 100
        field = "predicted_half_logit_contrast"
        self.assertEqual([r[field] for r in prediction_rows(studies)],
                         [r[field] for r in prediction_rows(self.studies)])

    def test_mismatched_context_and_incorrect_gain_are_rejected(self):
        studies = deepcopy(self.studies)
        case = studies[0]["published_month_angle_sweep"]["cases"][0]
        old_mode = case["mode"]
        case["mode"] = "different"
        with self.assertRaisesRegex(ValueError, "Context metadata differs"):
            list(prediction_rows(studies))
        case["mode"] = old_mode
        for p in case["contexts"][0]["points"]:
            if p["gain"] == 0.5:
                for field in ("fitted_norm", "applied_norm", "applied_plane_norm"):
                    p["number"][field] *= 1.1
        with self.assertRaisesRegex(ValueError, "Half-gain norm mismatch"):
            list(prediction_rows(studies))
