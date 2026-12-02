"""Check the cue boundaries, released intervention geometry and paired summaries."""

from math import isclose
from pathlib import Path
import re
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from prefix_transfer import (
        ARMS, QUESTIONS, SUMMARY, archive_rows, branch_tokens, compare_run,
        other, render, row_key, summary_rows,
    )


class PrefixTransferTest(TestCase):
    def test_branch_tokens_check_boundaries_only_within_formats(self):
        vocab = {}

        def encode(text):
            tokens = re.findall(r" ?[A-Za-z]+|[^A-Za-z]", text)
            return [vocab.setdefault(token, len(vocab)) for token in tokens]

        prefixes, cues, suffixes = branch_tokens(encode)
        self.assertEqual(len(prefixes), 8)
        self.assertEqual(len(set(cues.values())), 8)
        self.assertEqual(set(suffixes), set(QUESTIONS))
        self.assertNotEqual(prefixes["full_name", "April"][:-1], prefixes["abbreviation", "April"][:-1])

        def merged(text):
            if text.endswith("Oct is named"):
                return encode(text[:-len("Oct is named")]) + [-1]
            return encode(text)

        with self.assertRaisesRegex(ValueError, "tokenizer merge crossed"):
            branch_tokens(merged)


class PrefixTransferEvidenceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = archive_rows()
        cls.index = {row_key(row): row for row in cls.rows}
        cls.summary = list(summary_rows(cls.rows))

    def test_summary_reproduces_the_released_table(self):
        self.assertEqual(len(self.rows), 1536)
        self.assertEqual(len(self.summary), 192)
        self.assertEqual(render(self.summary), SUMMARY.read_bytes())
        self.assertEqual({r["arm"] for r in self.summary}, set(ARMS))

    def test_projection_energy_norms_and_cross_format_sources(self):
        for key, row in self.index.items():
            model, context, source, target, arm, question = key
            counterpart = self.index[model, other(context), source, target, arm, question]
            self.assertNotEqual(row["source_cue_id"], row["other_source_cue_id"])
            self.assertEqual(row["source_cue_id"], counterpart["other_source_cue_id"])
            self.assertEqual(row["cue_position"], counterpart["other_cue_position"])
            self.assertEqual(row["other_donor_norm"], counterpart["within_donor_norm"])
            self.assertEqual(row["donor_delta_cosine"], counterpart["donor_delta_cosine"])
            donor, plane, complement = (float(row[field]) for field in
                                       ("within_donor_norm", "lens_projection_norm", "lens_complement_norm"))
            self.assertTrue(isclose(donor ** 2, plane ** 2 + complement ** 2, rel_tol=1e-7))
            applied = float(row["applied_norm"])
            role_norms = {
                "source": 0., "within_donor": donor, "lens_projection": plane, "lens_complement": complement,
                "lens_projection_at_donor_norm": donor, "cross_format_delta": float(row["other_donor_norm"]),
            }
            if arm in role_norms:
                self.assertEqual(applied, role_norms[arm])
            self.assertEqual(row["delta_context"], "" if arm == "source" else
                             other(context) if arm == "cross_format_delta" else context)
            self.assertEqual(row["basis_context"], other(context) if arm == "cross_format_pca2_projection" else "")
            if row["projection_energy_fraction"] != "":
                energy = float(row["projection_energy_fraction"])
                native = plane if arm == "lens_projection_at_donor_norm" else applied
                self.assertAlmostEqual(energy, (native / donor) ** 2, places=7)
                self.assertLessEqual(energy, 1)
            if arm in {"lens_projection", "lens_complement"}:
                self.assertLess(float(row["lens_coordinate_max_abs_error"]), 1e-4)
            else:
                self.assertEqual(row["lens_coordinate_max_abs_error"], "")

    def test_paired_denominators_and_natural_agreement_are_separate_from_accuracy(self):
        for result in self.summary:
            model, context, arm, question = [result[k] for k in ("model", "context", "arm", "question")]
            joint = {"all_four": tuple(QUESTIONS), "report_and_successor": ("report", "successor")}
            qs = joint.get(question, (question,))
            ordered = [(r["source"], r["target"]) for r in self.rows
                       if (r["model"], r["context"], r["arm"], r["question"]) == (model, context, arm, "report")]
            current_wins, natural_matches, paired_size, paired_wins, paired_joint_wins = (0,) * 5
            report_only, successor_only = 0, 0
            for source, target in ordered:
                panel = [self.index[model, context, source, target, arm, q] for q in qs]
                alt = [self.index[model, other(context), source, target, arm, q] for q in qs]
                correct = all(r["winner_id"] == r["target_answer_id"] for r in panel)
                current_wins += correct
                natural_matches += all(r["winner_id"] == r["target_clean_id"] for r in panel)
                if question == "report_and_successor" and all(r[f"{role}_clean_id"] == r[f"{role}_answer_id"]
                                                               for r in panel for role in ("source", "target")):
                    report, successor = (r["winner_id"] == r["target_answer_id"] for r in panel)
                    report_only += report and not successor
                    successor_only += successor and not report
                if all(r[f"{role}_clean_id"] == r[f"{role}_answer_id"] for r in panel + alt for role in ("source", "target")):
                    paired_size += 1
                    paired_wins += correct
                    paired_joint_wins += correct and all(r["winner_id"] == r["target_answer_id"] for r in alt)
            self.assertEqual(result["all_pairs"], 12)
            self.assertEqual(result["all_wins"], current_wins)
            self.assertEqual(result["natural_target_matches"], natural_matches)
            self.assertEqual(result["paired_clean_pairs"], paired_size)
            self.assertEqual(result["paired_clean_wins"], paired_wins)
            self.assertEqual(result["paired_both_correct"], paired_joint_wins)
            if question == "report_and_successor":
                self.assertEqual(result["eligible_report_only"], report_only)
                self.assertEqual(result["eligible_successor_only"], successor_only)
        self.assertTrue(any(r["natural_target_matches"] > r["all_wins"] for r in self.summary))

    def test_replay_comparison_rejects_a_changed_winner(self):
        compare_run(self.rows, self.rows)
        changed = [row.copy() for row in self.rows]
        changed[0]["winner_id"] = str(int(changed[0]["winner_id"]) + 1)
        with self.assertRaisesRegex(ValueError, "winner_id"):
            compare_run(self.rows, changed)
