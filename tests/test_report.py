import importlib.util
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from month_swap.report import load, summarize, validate_norm

ROOT = Path(__file__).resolve().parents[1]


class EvidenceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = summarize(ROOT / "data")

    def test_claude_bound_is_sharp(self):
        counts = self.report["published"]
        directions = set(range(counts["month_pairs"]))
        self.assertEqual(counts["hits"]["number"], (1, 11))
        self.assertEqual(counts["hits"]["holiday"], (12, 6))
        possible = {
            len((set(number_hits) - {0}) & (directions - set(holiday_hits)))
            for number_hits in combinations(directions, 11) for holiday_hits in combinations(directions, 6)
        }
        self.assertEqual(possible, {4, 5, 6})
        self.assertEqual(counts["number_gain_and_holiday_loss"], [min(possible), max(possible)])

    def test_angle_witness_preserves_number_and_varies_holiday(self):
        angle = self.report["open_models"]
        self.assertEqual(angle["totals"], {"sweeps": 48, "fitted_losses": 7, "recovered_at_some_angle": 7})
        case = next(row for row in angle["october_to_april"] if row["model"].startswith("Qwen/")
                    and row["background_mask"] == 4 and row["gain"] == 1)
        self.assertEqual({point["number"]["greedy_text"].strip() for point in case["points"]}, {"four"})
        self.assertEqual({point["holiday"]["greedy_text"].strip() for point in case["points"]},
                         {"April", "Halloween", "Cin", "Easter"})
        self.assertEqual(case["points"][-1]["holiday"]["greedy_text"].strip(), "Easter")

    def test_angle_rewording_uses_original_selection_and_matched_denominators(self):
        wording = self.report["open_models"]["wordings"]
        for key, mirrors in (("starting_main", 0), ("counting_major", 1)):
            self.assertEqual(wording[key], {
                "original_failures": 7, "clean_eligible": 7, "repeated_failures": 5,
                "frozen_recovers": 4, "mirror_recovers": mirrors,
            })

    def test_protocol_differences_are_visible_in_the_archived_outcomes(self):
        result = self.report["open_model_protocol_checks"]
        qwen, smol = (result[name] for name in ("Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M"))
        self.assertEqual(qwen["clean_counts"], {"bare": 1, "worked": 8})
        self.assertEqual(smol["clean_counts"], {"bare": 4, "worked": 8})
        self.assertEqual(qwen["dose_counts"], [{"number": 6, "holiday": 3}, {"number": 6, "holiday": 4}])
        self.assertEqual(smol["dose_counts"], [{"number": 5, "holiday": 7}, {"number": 7, "holiday": 8}])
        self.assertEqual(smol["next_month"], {
            "final_token": {"hits": 0, "settings": 156}, "whole_query": {"hits": 0, "settings": 156},
        })

    def test_shared_fixed_contrast_example(self):
        case = self.report["july_to_february_fixed_contrast"]
        for model, holiday in (("Qwen/Qwen2.5-0.5B", "St"), ("HuggingFaceTB/SmolLM2-360M", "Chinese")):
            self.assertEqual(case[model], [
                {"number": "two", "holiday": "Valentine"}, {"number": "two", "holiday": holiday},
            ])

    def test_fixed_settings_do_not_transfer_to_additional_months(self):
        held = self.report["held_months"]
        self.assertEqual(set(held["eligible"]), {"december-to-november", "november-to-december"})
        self.assertEqual(held["shared_matches"], {"2/2 to 3/1": 0, "3/2 to 2/3": 0})
        case = held["december_to_november"]
        self.assertEqual(case["Qwen/Qwen2.5-0.5B"][1], {"number": "November", "holiday": "November"})
        self.assertEqual(case["HuggingFaceTB/SmolLM2-360M"][1], {"number": "eleven", "holiday": "November"})

    def test_checksum_rejects_changed_archive(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            for name in ("checksums.json", "published-counts.json", "month-replay.json"):
                (data / name).write_bytes((ROOT / "data" / name).read_bytes())
            (data / "published-counts.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected bytes"):
                load(data)

    def test_norm_check_rejects_wrong_angle(self):
        points = self.report["open_models"]["october_to_april"][0]["points"]
        with self.assertRaisesRegex(ValueError, "Recorded|Measured"):
            validate_norm(points[3], points[0], 0)

    def test_layout_detects_missing_routes_and_misplaced_weights(self):
        spec = importlib.util.spec_from_file_location("check_layout", ROOT / "scripts/check_layout.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        missing, misplaced = module.violations(module.REQUIRED - {"README.md"} | {"data/model.safetensors"})
        self.assertEqual(missing, ["README.md"])
        self.assertEqual(misplaced, ["data/model.safetensors"])
