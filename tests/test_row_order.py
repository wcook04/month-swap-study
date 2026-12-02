"""Check the crossed chart layouts, archived baseline and role-specific readouts."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from row_order import (
        ARMS, DAYS, EARLY_SETTINGS, LATE_SETTINGS, PAIRS, POST, PRE, ROLES, SUMMARY, archive_rows, baseline_rows,
        cache_key, candidate_roles, clean_eligible, compare_run, order, ordered_chart, prefix, render, role_win,
        row_key, summary_rows, tokenizations,
    )


class PanelDesignTest(TestCase):
    def test_every_late_chart_balances_positions_without_changing_assignments(self):
        for table in POST:
            for slot in range(len(DAYS)):
                self.assertEqual({order(late, table)[slot] for late in LATE_SETTINGS}, set(DAYS))
            for late in LATE_SETTINGS:
                self.assertEqual(ordered_chart(late, table), POST[table])
        for table in PRE:
            for pre in EARLY_SETTINGS:
                self.assertEqual(ordered_chart(pre, table), PRE[table])
        for day in DAYS:
            self.assertNotEqual(order("p0", "A").index(day), order("p0", "B").index(day))
            self.assertEqual(order("p0", "A").index(day), order("p1", "B").index(day))
            self.assertEqual(order("p0", "B").index(day), order("p1", "A").index(day))

    def test_the_four_distinct_pair_swaps_both_row_predictions(self):
        counted = 0
        for pre in EARLY_SETTINGS:
            for context in PRE:
                for table in POST:
                    for source, target in PAIRS:
                        roles = [candidate_roles(pre, late, context, source, target, table) for late in LATE_SETTINGS]
                        separates = [r for r in roles if r["post_target_row"] not in
                                     (r["recipient_target_row"], r["donor_target_row"])]
                        self.assertEqual(len(separates), 2)
                        diagnostic = [r for r in roles if r["four_distinct"]]
                        self.assertIn(len(diagnostic), (0, 2))
                        if diagnostic:
                            left, right = diagnostic
                            self.assertEqual(left["recipient_row_color"], right["donor_row_color"])
                            self.assertEqual(left["donor_row_color"], right["recipient_row_color"])
                            self.assertEqual(left["target_color"], right["target_color"])
                            self.assertEqual(left["source_color"], right["source_color"])
                            counted += 2
        self.assertEqual(counted, 64)

    def test_token_boundary_checks_keep_the_same_pre_cache_for_all_lookup_orders(self):
        vocab = {}

        def encode(text):
            return [vocab.setdefault(t, len(vocab)) for t in re.findall(r" ?[A-Za-z]+|[^A-Za-z]", text)]

        prefixes, suffixes, tokens = tokenizations(encode)
        self.assertEqual(len(prefixes), 24)
        self.assertEqual(len(suffixes), 11)
        for pre in EARLY_SETTINGS:
            for context in PRE:
                for day in DAYS:
                    self.assertEqual(prefixes[pre, context, day][-1], tokens[day])
                    for color in POST["C"].values():
                        self.assertNotIn(color, prefix(pre, context, day))

        def changed(text):
            if text == prefix("p0", "A", "Thursday"):
                return [-1] + encode(text)
            return encode(text)

        with self.assertRaisesRegex(ValueError, "Unexpected cue tokens"):
            tokenizations(changed)


class RowOrderEvidenceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = archive_rows()
        cls.index = {row_key(row): row for row in cls.rows}
        cls.summary = list(summary_rows(cls.rows))

    def test_measurements_and_summary_cover_every_condition(self):
        self.assertEqual(len(self.rows), 3456)
        self.assertEqual(len(self.index), len(self.rows))
        sizes = Counter((r["arm"], r["pre_setting"] == "fixed") for r in self.rows)
        for arm in ARMS:
            self.assertEqual(sizes[arm, True], 96)
            self.assertEqual(sizes[arm, False], 768)
        self.assertEqual(len(self.summary), 336)
        self.assertEqual(render(self.summary), SUMMARY.read_bytes())

    def test_fixed_order_is_the_original_archive(self):
        normalized = [{k: str(v) for k, v in row.items()} for row in baseline_rows()]
        actual = [r for r in self.rows if r["pre_setting"] == "fixed"]
        self.assertEqual(actual, normalized)
        self.assertTrue(all(r["target_answer_id"] == r["recipient_row_id"] == r["donor_row_id"] for r in actual))

    def test_roles_and_clean_references_are_consistent_at_each_order(self):
        for key, row in self.index.items():
            model, context, source, target, arm, pre, late, table = key
            expected = candidate_roles(pre, late, context, source, target, table)
            for field, value in expected.items():
                self.assertEqual(row[field], str(value))
            for control, field in (("no_edit", "source_clean_id"), ("clean_target", "target_clean_id")):
                self.assertEqual(row[field], self.index[model, context, source, target, control, pre, late, table]["winner_id"])
            if row["four_distinct"] == "True":
                self.assertEqual(len({row[k] for k in ("target_answer_id", "source_answer_id", "recipient_row_id", "donor_row_id")}), 4)
            for role in ROLES:
                if role_win(row, role):
                    self.assertEqual(int(row[f"{role}_rank"]), 1)
                    self.assertGreaterEqual(float(row[f"{role}_margin"]), 0)

    def test_same_cache_groups_keep_naming_and_score_two_and_four_order_eligibility(self):
        for arm in ARMS:
            cases = [r for r in self.rows if r["pre_setting"] != "fixed" and r["arm"] == arm]
            whole = defaultdict(list)
            for row in cases:
                whole[cache_key(row)].append(row)
            for panel in whole.values():
                self.assertEqual({r["late_setting"] for r in panel}, set(LATE_SETTINGS))
                self.assertEqual(len({(r["name_winner_id"], r["name_margin"], r["applied_norm"]) for r in panel}), 1)

            for stratum in ("all", "four_distinct"):
                subset = [[r for r in panel if clean_eligible(r) and
                           (stratum == "all" or r["four_distinct"] == "True")] for panel in whole.values()]
                result = next(r for r in self.summary if (r["model"], r["panel"], r["post_context"], r["stratum"], r["arm"])
                              == ("all", "counterpanel", "all", stratum, arm))
                self.assertEqual(result["trials"], 768 if stratum == "all" else 128)
                for n, key in ((2, "at_least_two"), (4, "all_four")):
                    eligible = [p for p in subset if len(p) >= n]
                    self.assertEqual(result[f"same_cache_chart_{key}_clean"], len(eligible))
                    self.assertEqual(result[f"same_cache_chart_{key}_clean_all_correct"],
                                     sum(all(role_win(r, "target") for r in panel) for panel in eligible))

    def test_replay_comparison_rejects_a_changed_winner_without_changed_rank(self):
        compare_run(self.rows, self.rows)
        changed = [row.copy() for row in self.rows]
        changed[0]["winner_id"] = str(int(changed[0]["winner_id"]) + 1)
        with self.assertRaisesRegex(ValueError, "winner_id"):
            compare_run(self.rows, changed)
