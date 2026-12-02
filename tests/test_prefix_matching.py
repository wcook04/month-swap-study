"""Audit matching, measured patch lengths and paired readouts without model weights."""

import csv
import json
from math import isclose
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from prefix_matching import (
        ARMS, BISECTION_STEPS, DOSES, IMPORTED, MARGIN_TOLERANCE, MATCHED, PROJECTION_ARMS, SUMMARY,
        archive_rows, clean_eligible, compare_run, designated_hit, match_dose, render, row_key, summary_rows,
        transfer_rows,
    )


class NamingDoseTest(TestCase):
    def test_first_crossing_is_chosen_even_with_a_second_crossing(self):
        evaluations = []

        def gap(dose):
            evaluations.append(dose)
            return 3 - 4 * (dose - 1) ** 2

        result = match_dose(1.9, gap)
        self.assertEqual(result.status, "matched")
        self.assertEqual(result.method, "bisection")
        self.assertLess(result.dose, .5)
        self.assertLessEqual(abs(result.gap - 1.9), MARGIN_TOLERANCE)
        self.assertEqual(evaluations, [dose for dose, _ in result.grid + result.refinements])
        self.assertIn((result.dose, result.gap), result.refinements)

    def test_unsupported_reference_remains_unmatched_without_extrapolation(self):
        result = match_dose(3, lambda dose: dose)
        self.assertEqual(result.status, "no_sampled_bracket")
        self.assertEqual(result.dose, max(DOSES))
        self.assertEqual(result.refinements, [])
        nonwinner = match_dose(0, lambda _: self.fail("Nonwinning references must not start search"))
        self.assertEqual(nonwinner.status, "nonwinning_reference")

    def test_a_bracket_alone_does_not_count_as_a_match(self):
        result = match_dose(1, lambda dose: 0. if dose < .7 else 2.)
        self.assertEqual(result.status, "bisection_exhausted")
        self.assertEqual(len(result.refinements), BISECTION_STEPS)
        self.assertGreater(abs(result.gap - 1.), MARGIN_TOLERANCE)

    def test_an_actual_positive_grid_hit_can_match_without_a_crossing(self):
        result = match_dose(1, lambda dose: .99 - (dose - .75) ** 2)
        self.assertEqual((result.status, result.method, result.dose), ("matched", "grid_tolerance", .75))
        result = match_dose(.01, lambda _: -.001)
        self.assertEqual(result.status, "no_sampled_bracket")


class MatchingEvidenceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = archive_rows()
        cls.index = {row_key(row): row for row in cls.rows}
        cls.summary = list(summary_rows(cls.rows))
        cls.original = {row_key(row): row for row in transfer_rows()}

    def test_archive_coverage_and_summary_bytes(self):
        self.assertEqual(len(self.rows), 1536)
        self.assertEqual(len(self.index), len(self.rows))
        self.assertEqual(len(self.summary), 240)
        self.assertEqual({row["arm"] for row in self.summary}, set(ARMS))
        self.assertEqual(render(self.summary), SUMMARY.read_bytes())

    def test_each_projection_has_the_requested_post_cast_length_and_native_controls_match(self):
        for key, row in self.index.items():
            model, context, source, target, arm, question = key
            if arm not in PROJECTION_ARMS and arm != IMPORTED:
                continue
            if arm == IMPORTED:
                prior_arm = "cross_format_delta"
                self.assertEqual(float(row["multiplier"]), 1.)
            else:
                direction, length = PROJECTION_ARMS[arm]
                length_reference = self.index[model, context, source, target, f"{length}_at_{length}_length", question]
                self.assertAlmostEqual(float(row["requested_norm"]), float(length_reference["native_norm"]), places=6)
                if direction != length:
                    continue
                prior_arm = {"lens": "lens_projection", "pca": "cross_format_pca2_projection"}[direction]
            previous = self.original[model, context, source, target, prior_arm, question]
            for field in ("winner_id", "target_rank", "target_clean_id", "source_clean_id"):
                self.assertEqual(row[field], previous[field])

        for row in self.rows:
            if row["requested_norm"]:
                achieved, requested = float(row["achieved_norm"]), float(row["requested_norm"])
                self.assertTrue(isclose(achieved, requested, abs_tol=2e-5, rel_tol=2e-6))

    def test_name_search_can_be_replayed_from_only_recorded_naming_gaps(self):
        for key, row in self.index.items():
            model, context, source, target, arm, question = key
            if arm != MATCHED or question != "report":
                continue
            cross = self.index[model, context, source, target, IMPORTED, question]
            raw_grid = json.loads(row["grid_name_gaps"])
            raw_refinement = json.loads(row["bisection_name_gaps"])
            reference = float(row["reference_name_gap"])
            self.assertEqual(reference, float(cross["target_minus_strongest_other_logit"]))
            if not clean_eligible(cross):
                self.assertEqual(row["match_status"], "ineligible_clean_name")
                self.assertEqual(raw_grid, [])
                continue
            probes = iter(raw_grid + raw_refinement)

            def next_probe(dose):
                expected, gap = next(probes)
                self.assertEqual(dose, expected)
                return gap

            match = match_dose(reference, next_probe)
            self.assertIsNone(next(probes, None))
            self.assertEqual(row["match_status"], match.status)
            self.assertEqual(row["match_method"], match.method)
            if match.status == "matched":
                self.assertTrue(designated_hit(row))
                self.assertEqual(float(row["multiplier"]), match.dose)
                self.assertEqual(float(row["candidate_name_gap"]), match.gap)
                self.assertLessEqual(abs(reference - float(row["target_minus_strongest_other_logit"])), MARGIN_TOLERANCE)
            else:
                for branch in ("report", "number", "holiday", "successor"):
                    absent = self.index[model, context, source, target, MATCHED, branch]
                    self.assertEqual(absent["achieved_norm"], "")
                    self.assertEqual(absent["winner_id"], "")

    def test_target_confidence_uses_the_strongest_other_token(self):
        for row in self.rows:
            if not row["winner_id"]:
                continue
            self.assertNotEqual(row["target_answer_id"], row["strongest_other_id"])
            margin = float(row["target_minus_strongest_other_logit"])
            winner_gap = float(row["winner_minus_runner_up_logit"])
            self.assertGreaterEqual(winner_gap, 0.)
            if designated_hit(row):
                self.assertEqual(int(row["target_rank"]), 1)
                self.assertEqual(margin, winner_gap)
            else:
                self.assertLessEqual(margin, 0.)

    def test_paired_function_counts_use_only_matching_named_prefixes(self):
        for question in ("report", "number", "holiday", "successor"):
            pairs = []
            for key, row in self.index.items():
                model, context, source, target, arm, q = key
                if arm == IMPORTED and q == question:
                    match = self.index[model, context, source, target, MATCHED, question]
                    if row["match_status"] == "matched" and clean_eligible(row):
                        pairs.append((designated_hit(row), designated_hit(match)))
            item = next(row for row in self.summary
                        if (row["model"], row["arm"], row["question"]) == ("all", IMPORTED, question))
            self.assertEqual(item["paired_eligible_pairs"], len(pairs))
            self.assertEqual(item["paired_arm_only"], sum(a and not b for a, b in pairs))
            self.assertEqual(item["paired_comparator_only"], sum(b and not a for a, b in pairs))
            self.assertEqual(item["paired_both_win"], sum(a and b for a, b in pairs))

    def test_figure_points_have_the_two_measured_margins_on_the_same_prefix(self):
        with (ROOT / "results/matched-successors.csv").open(newline="") as stream:
            cases = list(csv.DictReader(stream))
        self.assertEqual(len(cases), 48)
        plotted = 0
        for case in cases:
            key = tuple(case[k] for k in ("model", "context", "source", "target"))
            native = self.index[*key, MATCHED, "successor"]
            imported = self.index[*key, IMPORTED, "successor"]
            eligible_match = native["match_status"] == "matched" and clean_eligible(native)
            self.assertEqual(case["plotted"] == "True", eligible_match)
            for label, source in (("within", native), ("imported", imported)):
                self.assertEqual(case[f"{label}_successor_margin"], source["target_minus_strongest_other_logit"])
                self.assertEqual(case[f"{label}_successor_token"], source["winner"].strip())
            plotted += eligible_match
        self.assertEqual(plotted, 32)

    def test_replay_comparison_rejects_changed_winners(self):
        compare_run(self.rows, self.rows)
        changed = [row.copy() for row in self.rows]
        changed[0]["winner_id"] = str(int(changed[0]["winner_id"]) + 1)
        with self.assertRaisesRegex(ValueError, "winner_id"):
            compare_run(self.rows, changed)
