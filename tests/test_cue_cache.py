"""Verify cue-only cache splicing and the frozen factorial outcomes."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from cue_cache import (
        ARCHIVE, IMPORTED, SUMMARY, WITHIN, codes, compare_run, read_csv, render, splice, summary_rows, validate,
    )


class Tensor:
    """Minimal mutable sequence-axis view for testing cache writes without model dependencies."""

    ndim = 4

    def __init__(self, values, indices=None):
        self.values = values
        self.indices = range(len(values)) if indices is None else indices

    @property
    def shape(self):
        return (1, 1, len(self.indices), 1)

    def __getitem__(self, subscripts):
        return Tensor(self.values, self.indices[subscripts[-2]])

    def equal(self, other):
        return [self.values[i] for i in self.indices] == [other.values[i] for i in other.indices]

    def copy_(self, other):
        for left, right in zip(self.indices, other.indices, strict=True):
            self.values[left] = other.values[right]


class CueCacheTest(TestCase):
    def test_splice_preserves_stem_boundary_and_inputs(self):
        def cache(offset):
            return SimpleNamespace(layers=[
                SimpleNamespace(keys=Tensor([i, i + offset]), values=Tensor([i + 10, i + 10 + offset]))
                for i in range(3)
            ])

        early, late = cache(100), cache(200)
        out = splice(early, late, 1, 1)
        self.assertEqual([l.keys.values for l in out.layers], [[0, 100], [1, 101], [2, 202]])
        self.assertEqual([l.values.values for l in out.layers], [[10, 110], [11, 111], [12, 212]])
        out.layers[0].keys.values[1] = -1
        self.assertEqual(early.layers[0].keys.values, [0, 100])
        self.assertEqual(late.layers[0].keys.values, [0, 200])
        damaged = deepcopy(late)
        damaged.layers[2].values.values[0] = -1
        with self.assertRaisesRegex(ValueError, "pre-cue"):
            splice(early, damaged, 1, 1)

    def test_frozen_rows_include_clean_failures_and_native_successes(self):
        rows = read_csv(ARCHIVE)
        frozen = codes.archive_rows()
        index = validate(rows, frozen)
        self.assertEqual(len(index), 48 * 8 * 4)
        summary = list(summary_rows(index))
        self.assertEqual(len(summary), 96)
        self.assertEqual(render(summary), SUMMARY.read_bytes())
        for original in (WITHIN, IMPORTED):
            named = [r for r in summary if r["eligible_late"] and r["eligible_name"] and r[f"{original}_name_win"]]
            self.assertEqual(len(named), 40)
            self.assertEqual(sum(r[f"{original}_eligible_named_miss"] for r in named), 5)
        changed = [dict(r) for r in rows]
        compare_run(rows, changed)
        changed[0]["winner_id"] = "0"
        with self.assertRaises(ValueError):
            validate(changed, frozen)
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            compare_run(rows, changed)
