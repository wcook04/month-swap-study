"""Validate source/target pairing and the reported common-prefix intervention arms."""

import csv
from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase


ROOT = Path(__file__).resolve().parents[1]


class SharedPrefixTest(TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "data/shared-prefix.csv").open(newline="") as f:
            cls.rows = list(csv.DictReader(f))
        with (ROOT / "results/shared-prefix.csv").open(newline="") as f:
            cls.results = list(csv.DictReader(f))

    def test_clean_reference_is_identical_for_a_month_across_swaps(self):
        source_cells = {(r["model"], r["source"], r["question"]): r for r in self.rows if r["arm"] == "source"}
        self.assertEqual(len(source_cells), 24)
        for r in self.rows:
            for role in ("source", "target"):
                clean = source_cells[r["model"], r[role], r["question"]]
                expected = r[role + "_answer_id"]
                self.assertEqual(clean["source_answer_id"], expected)
                self.assertEqual(r[role + "_clean_hit"], str(clean["winner_id"] == expected))
            self.assertGreaterEqual(int(r["target_rank"]), 1)
            if r["winner_id"] == r["target_answer_id"]:
                self.assertEqual(int(r["target_rank"]), 1)

    def test_all_arms_have_the_same_pairs_and_question_specific_denominators(self):
        self.assertEqual(len(self.rows), 864)
        self.assertEqual(len(self.results), 72)
        for r in self.results:
            panel = [p for p in self.rows if all(p[k] == r[k] for k in ("model", "question", "arm"))]
            self.assertEqual(len({(p["source"], p["target"]) for p in panel}), 12)
            self.assertTrue(all(p["source"] != p["target"] for p in panel))
            eligible = [p for p in panel if p["source_clean_hit"] == p["target_clean_hit"] == "True"]
            for measured, items in (("all", panel), ("eligible", eligible)):
                self.assertEqual(int(r[measured + "_pairs"]), len(items))
                self.assertEqual(int(r[measured + "_wins"]),
                                 sum(p["winner_id"] == p["target_answer_id"] for p in items))
            target_winners = {p["source"]: p["winner_id"] for p in self.rows
                              if p["arm"] == "source" and p["model"] == r["model"] and p["question"] == r["question"]}
            self.assertEqual(int(r["natural_target_matches"]),
                             sum(p["winner_id"] == target_winners[p["target"]] for p in panel))
        sizes = Counter((p["model"], p["question"], p["eligible_pairs"]) for p in self.results)
        self.assertEqual(set(sizes.values()), {12})

    def test_donor_patch_reproduces_the_natural_target_including_clean_misses(self):
        donors = [r for r in self.results if r["arm"] == "donor"]
        self.assertEqual(sum(int(r["natural_target_matches"]) for r in donors), 72)
        self.assertEqual(sum(int(r["eligible_wins"]) for r in donors), 56)
        self.assertLess(sum(int(r["all_wins"]) for r in donors), 72)
        magnitudes = {}
        for r in self.rows:
            pair = (r["model"], *sorted((r["source"], r["target"])))
            norms = float(r["donor_norm"]), float(r["donor_plane_norm"])
            self.assertGreater(norms[0], norms[1])
            self.assertGreater(norms[1], 0)
            old = magnitudes.setdefault(pair, norms)
            for x, y in zip(old, norms, strict=True):
                self.assertAlmostEqual(x, y, places=5)
        self.assertEqual(len(magnitudes), 12)

    def test_replay_comparison_rejects_changed_winner_at_the_same_rank(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "changed.csv"
            records = [r.copy() for r in self.rows]
            records[0]["winner_id"] = str(int(records[0]["winner_id"]) + 1)
            with path.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
            result = subprocess.run([sys.executable, "scripts/shared_prefix.py", "--compare", str(path)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("winner_id", result.stderr)
