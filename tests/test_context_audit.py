"""Check archive joins and the populations behind the grouped context audit."""

from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from context_audit import IMPORTED, MARGINS, audit_rows, matching_archive, relative_distance, render, transfer_archive


class ContextAuditTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.transfer, cls.matched = transfer_archive(), matching_archive()
        cls.rows = list(audit_rows(cls.transfer, cls.matched))
        cls.index = {tuple(r[k] for k in ("analysis", "subset", "question", "measure", "a")): r for r in cls.rows}

    def test_saved_projection_and_donor_clean_crosscheck(self):
        self.assertEqual(render(self.rows), (ROOT / "results" / "context-audit.csv").read_bytes())
        broken = [r.copy() for r in self.transfer]
        imported = next(r for r in broken if r["arm"] == "cross_format_delta")
        imported["other_target_clean_id"] = str(int(imported["other_target_clean_id"]) + 1)
        with self.assertRaisesRegex(ValueError, "Inconsistent natural winners"):
            list(audit_rows(broken, self.matched))

    def test_context_agreement_uses_both_natural_targets_and_source_baselines(self):
        def target(subset, q):
            return self.index["context", subset, q, "imported_winner_agreement", "recipient_clean_target"]

        for subset, counts in (("all", (192, 159, 159, 137, 11)),
                               ("eligible", (146, 129, 134, 122, 5)),
                               ("natural_targets_differ", (48, 22, 22, 0, 4)),
                               ("eligible_natural_targets_differ", (19, 7, 12, 0, 0))):
            row = target(subset, "all")
            self.assertEqual(tuple(row[k] for k in ("n", "a_count", "b_count", "both_count", "neither_count")), counts)
        self.assertEqual([(target("eligible_errors", q)["n"], target("eligible_errors", q)["b_count"])
                          for q in ("number", "holiday", "successor")], [(6, 6), (6, 4), (5, 2)])
        source = self.index["context", "eligible_errors", "all", "imported_winner_agreement", "recipient_clean_source"]
        self.assertEqual((source["a_count"], source["b_count"]), (0, 1))
        competitor = self.index["context", "eligible_errors", "all", "matches_matched_native_strongest_other", "imported_winner"]
        self.assertEqual((competitor["n"], competitor["a_count"]), (16, 13))

    def test_name_matched_comparison_uses_paired_branch_margins(self):
        wins = self.index["paired", "matched_name", "successor", "designated_target_wins", IMPORTED]
        self.assertEqual(tuple(wins[k] for k in ("n", "a_count", "b_count", "both_count", "neither_count")),
                         (32, 28, 31, 28, 1))
        for q, n, source_delta, competitor_delta, source_higher, competitor_higher in (
            ("report", 36, 3.206494, .001381, 33, 18),
            ("number", 30, 1.760222, .403764, 27, 15),
            ("holiday", 17, 1.720242, .206158, 16, 11),
            ("successor", 32, 1.858044, -.089417, 29, 15),
        ):
            for margin, difference, higher in zip(MARGINS, (source_delta, competitor_delta),
                                                   (source_higher, competitor_higher), strict=True):
                row = self.index["paired", "matched_name", q, margin, IMPORTED]
                self.assertEqual((row["n"], row["a_higher"]), (n, higher))
                self.assertAlmostEqual(row["mean_a_minus_b"], difference, places=6)

    def test_pca_advantage_survives_both_length_matches(self):
        for scale, higher, pca_distance, lens_distance in (("lens_length", 130, .890963, .985356),
                                                         ("pca_length", 133, .697980, 1.114952)):
            row = self.index["paired", scale, "all", MARGINS[1], f"pca_at_{scale}"]
            self.assertEqual((row["n"], row["a_higher"]), (146, higher))
            distance = self.index["geometry", scale, "", "distance_to_natural_target_over_donor", "pca"]
            self.assertEqual((distance["n"], distance["b_higher"]), (48, 48))
            self.assertAlmostEqual(distance["a_median"], pca_distance, places=6)
            self.assertAlmostEqual(distance["b_median"], lens_distance, places=6)
        self.assertAlmostEqual(relative_distance(.6, .6), .8)
