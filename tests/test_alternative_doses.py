"""Check endpoint deduplication and the archived all-bracket dose replay."""

from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from alternative_doses import (
        ARCHIVE, SUMMARY, brackets, compare_run, frozen_rows, panels, read_csv, refine, render, summary_rows,
        validate_archive,
    )


class AlternativeDosesTest(TestCase):
    def test_exact_roots_are_singletons_including_terminal_endpoint(self):
        grid = [(0, 1), (1, 0), (2, 1), (3, 2), (4, 0), (5, 1)]
        self.assertEqual(list(brackets(1, grid)), [
            (grid[0], grid[0]), (grid[2], grid[2]), (grid[3], grid[4]), (grid[5], grid[5]),
        ])

    def test_unverified_crossing_is_retained(self):
        match = refine(1, (0., 0.), (1., 2.), lambda dose: 2. if dose >= .5 else 0.)
        self.assertEqual(match.status, "bisection_exhausted")
        self.assertTrue(match.refinements)
        self.assertIn(match.gap, (0., 2.))

    def test_summarizes_all_frozen_prefixes_and_checks_each_earliest_branch(self):
        source = panels(frozen_rows())
        raw = read_csv(ARCHIVE)
        summary = list(summary_rows(validate_archive(raw, source), source))
        self.assertEqual(render(summary), SUMMARY.read_bytes())
        self.assertEqual(len(summary), 48)
        self.assertEqual(sum(row["prefix_with_verified_root"] for row in summary), 36)
        self.assertEqual(sum(row["attempted_brackets"] for row in summary), 64)
        self.assertEqual(sum(row["verified_roots"] for row in summary), 64)
        self.assertEqual(sum(row["alternative_verified_roots"] for row in summary), 28)
        self.assertEqual(sum(row["alternate_roots_changing_any_function_token"] for row in summary), 15)
        self.assertEqual(sum(row["alternate_roots_changing_eligible_function_win"] for row in summary), 5)
        self.assertEqual(sum(row["earliest_imported_miss_within_win_on_eligible_successor"] for row in summary), 3)
        disagreements = [row for row in summary if row["earliest_imported_miss_within_win_on_eligible_successor"]]
        self.assertEqual(sorted(row["verified_roots"] for row in disagreements), [1, 1, 2])
        self.assertTrue(all(row["all_verified_roots_win_eligible_successor_on_earliest_disagreement"]
                            for row in disagreements))
        changed = [row.copy() for row in raw]
        compare_run(raw, changed)
        measured = next(row for row in changed if row["winner_id"])
        measured["winner_id"] = str(int(measured["winner_id"]) + 1)
        with self.assertRaises(ValueError):
            validate_archive(changed, source)
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            compare_run(raw, changed)
