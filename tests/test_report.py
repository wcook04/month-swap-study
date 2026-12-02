import csv
import importlib.util
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from month_swap.circuit_diff import audit_circuit_diff
from month_swap.fact_control import audit_fact_control
from month_swap.report import inspect_case, load, summarize, validate_norm
from month_swap.reproduce import TRANSFER, compare_panel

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
        self.assertEqual(counts["joint_number_holiday"], {
            "original_strength": 1, "double_strength_bounds": [5, 6],
        })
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
            "final_token": {"hits": 0, "settings": 156, "source_successor": 70, "target_month_itself": 74},
            "whole_query": {"hits": 0, "settings": 156, "source_successor": 85, "target_month_itself": 65},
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

    def test_same_settings_are_joined_across_both_paraphrases(self):
        open_models = self.report["open_models"]
        self.assertEqual(len(open_models["wording_settings"]), 7)
        self.assertEqual(open_models["joint_paraphrase_recovery"], {
            "paraphrases": ("starting_main", "counting_major"),
            "matched_failure_settings": 5,
            "frozen_repairs_both_paraphrases": 3,
            "mirror_repairs_both_paraphrases": 0,
            "frozen_repairs_one_paraphrase": 2,
        })
        october = [row for row in open_models["wording_settings"] if row["case_id"] == "october-to-april"]
        self.assertEqual([row["gain"] for row in october], [0.5, 1])
        self.assertEqual([row["wordings"]["counting_major"]["answers"]["frozen"]["holiday"] for row in october],
                         ["Easter", "Cin"])

    def test_all_discovery_sweeps_measure_helpful_and_harmful_rotations(self):
        self.assertEqual(self.report["open_models"]["discovery_scope"], {
            "number_correct_at_every_angle": 33,
            "holiday_correctness_varies_with_number_preserved": 10,
            "both_answers_correct_at_both_anchors": 13,
            "rotation_introduces_holiday_loss_with_number_preserved": 6,
        })

    def test_case_lookup_keeps_discovery_and_held_month_controls(self):
        focus = inspect_case(ROOT / "data", "october-to-april", "qwen05")
        self.assertEqual(focus["published_claude_original_strength"]["source"], "October")
        qwen, = focus["open_model_measurements"].values()
        self.assertIn(TRANSFER, qwen["controls"])
        self.assertIn("published_month_angle_sweep", qwen["controls"])

        held = inspect_case(ROOT / "data", "december-to-november", "all")
        self.assertIsNone(held["published_claude_original_strength"])
        self.assertEqual(len(held["open_model_measurements"]), 2)
        for model in held["open_model_measurements"].values():
            self.assertIn("held_month_final_block_sites", model["controls"])
            self.assertEqual(set(model["held_month_clean_baselines"]), {"December", "November"})

    def test_norm_controls_and_third_function_are_recomputed(self):
        results = self.report["same_size_controls"]
        self.assertEqual(len(results["fitted_failures"]), 7)
        self.assertEqual(results["controls"], {
            "in_plane": {"number_only": 8, "number_retained": 13, "trials": 14},
            "off_plane": {"number_only": 3, "number_retained": 27, "trials": 28},
        })
        rows = self.report["four_function_witness"]["late_strengths"]
        self.assertEqual([key for key, result in rows[2].items() if result["hit"]], ["number", "season"])
        self.assertEqual([key for key, result in rows[1.25].items() if result["hit"]], ["number", "holiday"])
        self.assertEqual(rows[1.25]["season"]["answer"], "winter")

    def test_reproduction_rejects_changed_readout(self):
        _, studies = load(ROOT / "data")
        expected = studies[0][TRANSFER]
        current = deepcopy(expected)
        self.assertEqual(compare_panel(expected, current, TRANSFER), 63)
        current["cases"][0]["wordings"][0]["points"][0]["holiday"]["greedy_text"] = "different"
        with self.assertRaisesRegex(ValueError, "Readout differs"):
            compare_panel(expected, current, TRANSFER)

    def test_checksum_rejects_changed_archive(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            for name in ("checksums.json", "published-counts.json", "month-replay.json"):
                (data / name).write_bytes((ROOT / "data" / name).read_bytes())
            (data / "published-counts.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected bytes"):
                load(data)

    def test_literal_rank_uses_same_labels_on_recorded_angle_answers(self):
        self.assertEqual(self.report["angle_scoring_audit"], {
            "discovery": {"answers": 1200, "disagreements": 0},
            "wording_transfer": {"answers": 252, "disagreements": 0},
        })

    def test_factual_companion_recomputes_geometry_and_counts_for_every_case(self):
        result = audit_fact_control(ROOT / "data")
        self.assertEqual(result["case_count"], 206)
        self.assertEqual(result["donor_hits"], {
            "full": 59, "answer_gradient": 15, "answer_orthogonal": 24, "random_orthogonal": 0,
        })
        self.assertEqual(result["retained_full_hits"], {
            "full": 59, "answer_gradient": 13, "answer_orthogonal": 24, "random_orthogonal": 0,
        })
        self.assertEqual(result["component_overlap_on_full_hits"], {
            "both": 4, "projection_only": 9, "remainder_only": 20, "neither": 26,
        })
        self.assertEqual(result["remainder_hits_beating_full_donor_probability"], 5)
        self.assertLess(result["worst_relative_norm_error"], 2e-8)
        self.assertLess(result["max_abs_first_order_logprob_delta"]["answer_orthogonal"], 1.2e-7)
        example = result["example"]
        self.assertEqual(example["clean_readout"]["generated_text"].strip(), "Dutch.")
        self.assertEqual(example["runs"]["answer_orthogonal"]["first_token"].strip(), "Russian")
        self.assertAlmostEqual(example["donor_first_token_probability"]["answer_orthogonal"], 0.6003, places=4)

    def test_norm_check_rejects_wrong_angle(self):
        points = self.report["open_models"]["october_to_april"][0]["points"]
        with self.assertRaisesRegex(ValueError, "Recorded|Measured"):
            validate_norm(points[3], points[0], 0)

    def test_paper_caption_tables_identify_the_measured_cases(self):
        manuscript = (ROOT / "paper/month-swaps.tex").read_text()
        def paper_rows(name):
            self.assertIn(f"\\studyfile{{results/{name}}}", manuscript)
            with (ROOT / "results" / name).open(newline="") as source:
                return list(csv.DictReader(source))

        counts = paper_rows("table-1-month-counts.csv")
        self.assertEqual({row["function"]: (int(row["original_hits"]), int(row["double_hits"]))
                          for row in counts}, self.report["published"]["hits"])
        angles = paper_rows("table-2-october-april.csv")
        self.assertEqual([int(row["angle_deg"]) for row in angles], list(range(0, 360, 30)))
        self.assertEqual({row["number"] for row in angles}, {"four"})
        self.assertEqual([row["holiday"] for row in angles].count("Easter"), 1)
        wording = paper_rows("table-3-wording-transfer.csv")
        self.assertEqual(len(wording), 21)
        for field, count in (("repeated_failure", 5), ("frozen_repairs", 3), ("mirror_repairs", 0)):
            paired = [{(r["model"], r["case_id"], r["background_mask"], r["gain"]) for r in wording
                       if r["wording"] == variant and r[field] == "True"}
                      for variant in ("starting_main", "counting_major")]
            self.assertEqual(len(paired[0] & paired[1]), count)

    def test_four_answer_figure_shows_which_questions_switch(self):
        name = "figure-5-four-answers.csv"
        manuscript = (ROOT / "paper/month-swaps.tex").read_text()
        self.assertIn(f"\\studyfile{{results/{name}}}", manuscript)
        with (ROOT / "results" / name).open(newline="") as source:
            rows = list(csv.DictReader(source))
        witness = self.report["four_function_witness"]
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual((row["model"], row["case_id"]), (witness["model"], witness["id"]))
            result = witness["late_strengths"][float(row["late_strength"])][row["question"]]
            self.assertEqual((row["answer"], row["correct"]), (result["answer"], str(result["hit"])))
        hits = {strength: {row["question"] for row in rows
                           if row["late_strength"] == strength and row["correct"] == "True"}
                for strength in ("2", "1.25")}
        self.assertEqual(hits, {"2": {"number", "season"}, "1.25": {"number", "holiday"}})

    def test_figure_strengths_and_repair_angles_match_the_archive(self):
        with (ROOT / "results/figure-2-strengths.csv").open(newline="") as source:
            curves = list(csv.DictReader(source))
        self.assertEqual(len(curves), 26)
        _, studies = load(ROOT / "data")
        for study in studies:
            condition = "reordered_examples" if "reordered_examples" in study["conditions"] else "worked_examples"
            expected = study["conditions"][condition]["strength_summary"]
            points = [row for row in curves if row["model"] == study["model"]]
            self.assertEqual([(float(r["strength"]), int(r["number_hits"]), int(r["holiday_hits"])) for r in points],
                             [(r["alpha"], r["number_hits"], r["holiday_hits"]) for r in expected])
            self.assertEqual({int(r["directions"]) for r in points}, {12})

        with (ROOT / "results/month-angles.csv").open(newline="") as source:
            full = {(r["model"], r["swap"], int(r["background_mask"]), float(r["gain"]), r["angle_deg"]): r
                    for r in csv.DictReader(source) if r["panel"] == "discovery"}
        with (ROOT / "results/figure-3-repair-angles.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 84)
        settings = set()
        for row in rows:
            key = (row["model"], row["swap"], int(row["background_mask"]), float(row["gain"]))
            angle = row["angle_deg"]
            raw = full[(*key, angle)]
            self.assertEqual((row["number"], row["holiday"]), (raw["number_output"], raw["holiday_output"]))
            self.assertEqual(row["both_correct"] == "True",
                             raw["number_target_rank"] == raw["holiday_target_rank"] == "1")
            settings.add((*key, angle))
        self.assertEqual(len(settings), 84)
        self.assertEqual(len({key[:-1] for key in settings}), 7)

    def test_prompt_walkthrough_and_chosen_angles_match_the_original_runs(self):
        with (ROOT / "results/protocol-october-april.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 6)
        _, studies = load(ROOT / "data")
        study, = [study for study in studies if study["model"] == "Qwen/Qwen2.5-0.5B"]
        panel = study["published_month_angle_transfer"]
        case, = [case for case in panel["cases"] if case["case_id"] == "october-to-april"]
        for row in rows:
            clean = panel["clean_baselines"][row["wording"]]["October"][row["question"]]
            self.assertEqual(row["query"], clean["prompt"].splitlines()[-1])
            self.assertEqual(row["clean_source"], clean["greedy_text"].strip())
            wording, = [w for w in case["wordings"] if w["wording"] == row["wording"]]
            for arm, angle, gain in (("omitted", "omitted", 0), ("fitted", 0, 1),
                                    ("chosen", case["frozen_angle"], 1), ("mirror", case["mirror_angle"], 1)):
                point, = [p for p in wording["points"] if p["direction"] == angle and p["gain"] == gain]
                self.assertEqual(row[arm], point[row["question"]]["greedy_text"].strip())
                self.assertEqual(float(row[arm + "_norm"]), point[row["question"]]["applied_norm"])
        with (ROOT / "results/figure-3-repair-angles.csv").open(newline="") as source:
            plotted = {(r["model"], r["swap"], int(r["background_mask"]), float(r["gain"]), int(r["angle_deg"]))
                       for r in csv.DictReader(source) if r["angle_carried_to_rewordings"] == "True"}
        self.assertEqual(plotted, {(r["model"], r["case_id"], r["background_mask"], r["gain"], r["frozen_angle"])
                                   for r in self.report["open_models"]["wording_settings"]})

    def test_reader_csv_preserves_published_and_local_rotation_labels(self):
        with (ROOT / "results/fact-cases.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        outcomes = [(row["published_rotation_donor_hit"], row["full_donor_hit"]) for row in rows]
        self.assertEqual(len(rows), 206)
        self.assertEqual([outcomes.count(pair) for pair in (("1", "1"), ("1", "0"), ("0", "1"), ("0", "0"))],
                         [57, 9, 2, 138])

    def test_circuit_diff_paired_doses_and_exception(self):
        result = audit_circuit_diff(ROOT / "data")
        self.assertEqual((result["rows"], result["edits"]), (6216, 12))
        self.assertEqual((result["top_configurations"], result["qualifying_top_configurations"]), (432, 64))
        for arm, expected in ((1, 62), (2, 10), (3, 43)):
            self.assertEqual(result["top_doses_by_arm"][arm],
                             {"primary_recovered": expected, "other_opposed": expected})
        witness, = result["joint_recoveries_all_kinds"]
        self.assertEqual((witness["csv_line"], witness["edit_id"], witness["kind"]), (3262, "cf3492", "random"))

    def test_layout_detects_missing_routes_and_misplaced_weights(self):
        spec = importlib.util.spec_from_file_location("check_layout", ROOT / "scripts/check_layout.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        missing, misplaced = module.violations(module.REQUIRED - {"README.md"} | {"data/model.safetensors"})
        self.assertEqual(missing, ["README.md"])
        self.assertEqual(misplaced, ["data/model.safetensors"])
