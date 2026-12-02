"""Check prompt isolation, recorded code roles and weekday intervention summaries."""

from math import isclose
from pathlib import Path
import re
import sys
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from context_codes import (
        ARMS, CHART, DAYS, EXAMPLE, POST, PRE, SUFFIXES, SUMMARY, answer, archive_rows,
        assertions_about_tokens, clean_eligible, compare_run, designated_hit, other, pre_code_roles,
        prefix, render, row_key, summary_rows,
    )


class PromptDesignTest(TestCase):
    def test_assigned_codes_are_balanced_and_post_palette_occurs_only_after_the_cue(self):
        pre, post = (set(next(iter(books.values())).values()) for books in (PRE, POST))
        self.assertTrue(pre.isdisjoint(post))
        for table in (*PRE.values(), *POST.values()):
            self.assertEqual(tuple(table), DAYS)
            self.assertEqual(len(set(table.values())), len(DAYS))
        self.assertEqual({frozenset(table.values()) for table in PRE.values()}, {frozenset(pre)})
        self.assertEqual({frozenset(table.values()) for table in POST.values()}, {frozenset(post)})
        for day in DAYS:
            self.assertNotEqual(PRE["A"][day], PRE["B"][day])
            self.assertNotEqual(POST["C"][day], POST["D"][day])
            self.assertNotIn(day, EXAMPLE)
            for context in PRE:
                self.assertTrue(prefix(context, day).endswith("Chosen weekday: " + day))
                for color in post:
                    self.assertNotIn(color, prefix(context, day))
                    self.assertNotIn(color, SUFFIXES["report"])
                    self.assertNotIn(color, SUFFIXES["pre_code"])

    def test_pre_code_ambiguities_are_retained_and_explicit(self):
        cases = [(context, source, target) for context in PRE for source in DAYS for target in DAYS if source != target]
        conditions = [pre_code_roles(*case) for case in cases]
        self.assertEqual(sum(row["pre_context_informative"] for row in conditions), 16)
        for row in conditions:
            self.assertNotEqual(row["recipient_pre_target_code"], row["donor_pre_target_code"])
            self.assertEqual(row["pre_context_informative"], row["recipient_pre_source_code"] != row["donor_pre_target_code"])

    def test_token_checks_require_a_shared_cue_and_unmerged_branch(self):
        vocab = {}

        def encode(text):
            return [vocab.setdefault(token, len(vocab)) for token in re.findall(r" ?[A-Za-z]+|[^A-Za-z]", text)]

        prefixes, cues, suffixes, target_ids = assertions_about_tokens(encode)
        self.assertEqual(len(prefixes), 8)
        self.assertEqual(set(suffixes), set(SUFFIXES))
        self.assertEqual(len(cues), 4)
        for day in DAYS:
            self.assertEqual(prefixes["A", day][-1], prefixes["B", day][-1])
            self.assertEqual(target_ids["A", day, "post_c"], target_ids["B", day, "post_c"])
            self.assertNotEqual(target_ids["A", day, "post_c"], target_ids["A", day, "post_d"])

        def merged(text):
            if text.endswith(SUFFIXES["report"]):
                return encode(text[:-len(SUFFIXES["report"])]) + [-1]
            return encode(text)

        with self.assertRaisesRegex(ValueError, "merge across cue or answer boundary"):
            assertions_about_tokens(merged)


class ContextCodeEvidenceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = archive_rows()
        cls.index = {row_key(row): row for row in cls.rows}
        cls.summary = list(summary_rows(cls.rows))

    def test_archive_coverage_and_summary(self):
        self.assertEqual(len(self.rows), 768)
        self.assertEqual(len(self.index), 768)
        self.assertEqual(len(self.summary), 140)
        self.assertEqual(render(self.summary), SUMMARY.read_bytes())
        self.assertEqual({r["arm"] for r in self.summary}, set(ARMS))

    def test_code_roles_and_clean_winners_are_independent_of_the_intervention(self):
        for key, row in self.index.items():
            model, context, source, target, arm, question = key
            opposite = self.index[model, other(context), source, target, arm, question]
            baseline = self.index[model, context, source, target, "no_edit", question]
            clean = self.index[model, context, source, target, "clean_target", question]
            self.assertEqual(row["source_clean_id"], baseline["winner_id"])
            self.assertEqual(row["target_clean_id"], clean["winner_id"])
            self.assertEqual(row["source_answer"], answer(context, source, question))
            self.assertEqual(row["target_answer"], answer(context, target, question))
            self.assertEqual(row["donor_pre_target_id"], self.index[model, other(context), source, target, arm, "pre_code"]["target_answer_id"])
            for field, expected in pre_code_roles(context, source, target).items():
                self.assertEqual(row[field], str(expected))
            for field in ("source_cue_id", "target_cue_id", "cue_position", "block"):
                self.assertEqual(row[field], opposite[field])
            self.assertEqual(row["post_context"], CHART[question])
            if CHART[question]:
                self.assertEqual(row["target_answer_id"], opposite["target_answer_id"])
                self.assertNotEqual(row["target_answer_id"], row["donor_pre_target_id"])

    def test_patch_magnitudes_and_confidence_use_the_recorded_token_roles(self):
        for key, row in self.index.items():
            model, context, source, target, arm, question = key
            opposite = self.index[model, other(context), source, target, arm, question]
            self.assertEqual(row["within_norm"], opposite["imported_norm"])
            self.assertAlmostEqual(float(row["delta_cosine"]), float(opposite["delta_cosine"]), places=10)
            fields = {"within_context": "within_norm", "imported_context": "imported_norm"}
            if arm in fields:
                self.assertTrue(isclose(float(row["applied_norm"]), float(row[fields[arm]]),
                                        abs_tol=2e-5, rel_tol=2e-6))
            else:
                self.assertEqual(float(row["applied_norm"]), 0.)
            if designated_hit(row):
                self.assertEqual(int(row["target_rank"]), 1)
                self.assertEqual(row["target_minus_strongest_other_logit"], row["winner_minus_runner_up_logit"])
            else:
                self.assertLessEqual(float(row["target_minus_strongest_other_logit"]), 0.)
            if question == "pre_code" and row["source_answer_id"] == row["donor_pre_target_id"]:
                self.assertEqual(row["source_rank"], row["donor_pre_target_rank"])
                self.assertEqual(row["source_minus_strongest_other_logit"],
                                 row["donor_pre_target_minus_strongest_other_logit"])

    def test_pre_context_and_post_eligibility_denominators_are_reported_separately(self):
        for arm in ARMS:
            pooled = {r["question"]: r for r in self.summary if r["model"] == "all" and r["arm"] == arm}
            pre = pooled["pre_code"]
            rows = [r for r in self.rows if (r["arm"], r["question"]) == (arm, "pre_code")]
            eligible = [r for r in rows if clean_eligible(r)]
            informative = [r for r in eligible if r["pre_context_informative"] == "True"]
            self.assertEqual(pre["trials"], 48)
            self.assertEqual(pre["informative_pre_trials"], 32)
            self.assertEqual(pre["uninformative_pre_trials"], 16)
            self.assertEqual(pre["eligible_trials"], len(eligible))
            self.assertEqual(pre["informative_pre_eligible_trials"], len(informative))
            self.assertEqual(pre["informative_pre_eligible_recipient_hits"], sum(map(designated_hit, informative)))
            self.assertEqual(pre["informative_pre_eligible_donor_hits"],
                             sum(r["winner_id"] == r["donor_pre_target_id"] for r in informative))
            for field in ("trials", "correct", "eligible_trials", "eligible_correct"):
                self.assertEqual(pooled["post_pooled"][field], pooled["post_c"][field] + pooled["post_d"][field])
            self.assertEqual(pooled["both_post"]["trials"], 48)
            self.assertLessEqual(pooled["both_post"]["eligible_trials"],
                                 min(pooled["post_c"]["eligible_trials"], pooled["post_d"]["eligible_trials"]))

    def test_replay_comparison_detects_a_changed_winner_at_the_same_rank(self):
        compare_run(self.rows, self.rows)
        changed = [row.copy() for row in self.rows]
        changed[0]["winner_id"] = str(int(changed[0]["winner_id"]) + 1)
        with self.assertRaisesRegex(ValueError, "winner_id"):
            compare_run(self.rows, changed)
