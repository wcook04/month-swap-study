"""Recompute the paper's results from the released numeric records."""

import argparse
from collections import Counter
import json
from math import cos, isclose, radians, sin
from pathlib import Path

from .circuit_diff import audit_circuit_diff
from .fact_control import audit_fact_control
from .published import rebuild
from .reproduce import reproduce
from .replay import MODEL_STUDIES, PUBLISHED_ANGLE_WORDINGS, TASKS, WORDING_REFERENCE, frozen_recovery_angles
from .sources import atomic_write, digest, encode, fetch_models, require


def load(data_dir):
    checked = {}
    expected = json.loads((data_dir / "checksums.json").read_bytes())
    for name in ("published-counts.json", "month-replay.json"):
        raw = (data_dir / name).read_bytes()
        require(digest(raw) == expected[name], f"Unexpected bytes: {name}")
        checked[name] = json.loads(raw)
    return checked["published-counts.json"]["studies"][0], checked["month-replay.json"]["studies"]


def both(point):
    return all(point[task]["target_hit"] for task in TASKS)


def number_only(point):
    return point["number"]["target_hit"] and not point["holiday"]["target_hit"]


def indexed(panel):
    result = {(row["direction"], row["gain"]): row for row in panel["points"]}
    require(len(result) == len(panel["points"]), "Duplicate measurement")
    return result


def validate_norm(row, reference, angle):
    for task in TASKS:
        a, b = row[task], reference[task]
        norm = b["fitted_norm"]
        for field in ("fitted_norm", "applied_norm", "applied_plane_norm"):
            require(isclose(a[field], norm, rel_tol=2e-5, abs_tol=2e-5),
                    f"Norm differs at {angle} degrees on {task}")
        require(abs((a["cosine"] - cos(radians(angle))) * norm) < 2e-5
                and abs((a["sine"] - sin(radians(angle))) * norm) < 2e-5,
                f"Measured angle differs on {task}")


def angle_results(studies):
    totals, discovery, curves, recovery_angles = Counter(), Counter(), [], []
    transfer_rows = []
    by_wording = {name: Counter() for name in PUBLISHED_ANGLE_WORDINGS}
    for study in studies:
        original = study["published_month_angle_sweep"]
        transfer = study["published_month_angle_transfer"]
        require(transfer["reference_sha256"] == digest(encode(original)), "Angle transfer input differs")
        anchors = {}
        for case in original["cases"]:
            for context in case["contexts"]:
                panel = indexed(context)
                anchors[case["id"], context["background_mask"]] = panel
                for gain in (0.5, 1.0):
                    fitted = panel[0, gain]
                    measured = [panel[angle, gain] for angle in range(0, 360, 30)]
                    for point in measured:
                        validate_norm(point, fitted, point["direction"])
                    lost = both(panel["omitted", 0]) and number_only(fitted)
                    all_number = all(point["number"]["target_hit"] for point in measured)
                    holiday_hits = {point["holiday"]["target_hit"] for point in measured}
                    both_anchors = both(panel["omitted", 0]) and both(fitted)
                    discovery.update({
                        "number_correct_at_every_angle": int(all_number),
                        "holiday_correctness_varies_with_number_preserved": int(all_number and len(holiday_hits) == 2),
                        "both_answers_correct_at_both_anchors": int(both_anchors),
                        "rotation_introduces_holiday_loss_with_number_preserved": int(
                            both_anchors and any(map(number_only, measured))
                        ),
                    })
                    totals["sweeps"] += 1
                    totals["fitted_losses"] += lost
                    totals["recovered_at_some_angle"] += lost and any(map(both, measured))
                    if case["id"] == "october-to-april":
                        curves.append({
                            "model": study["model"], "background_mask": context["background_mask"],
                            "gain": gain, "points": measured,
                        })
        for selected, case in zip(frozen_recovery_angles(original), transfer["cases"], strict=True):
            require(all(case[key] == value for key, value in selected.items()), "Angle selected on different evidence")
            recovery_angles.append({"model": study["model"], **selected})
            angle, mirror = case["frozen_angle"], case["mirror_angle"]
            prior = anchors[case["case_id"], case["background_mask"]]
            rows = {}
            for gain in (0.5, 1.0):
                if both(prior["omitted", 0]) and number_only(prior[0, gain]):
                    rows[gain] = {"model": study["model"], **selected, "gain": gain, "wordings": {}}
            seen = set()
            for wording in case["wordings"]:
                name = wording["wording"]
                require(name not in seen, "Duplicate wording")
                seen.add(name)
                panel = indexed(wording)
                clean = transfer["clean_baselines"][name]
                eligible = all(both(clean[case[key]]) for key in ("source", "target"))
                original_clean = transfer["clean_baselines"]["original"]
                require(all(clean[case["source"]][task]["final_token_id"]
                            == original_clean[case["source"]][task]["final_token_id"] for task in TASKS),
                        "Final query token differs after rewording")
                for gain, row in rows.items():
                    for rotation in (0, angle, mirror):
                        validate_norm(panel[rotation, gain], panel[0, gain], rotation)
                    repeated = eligible and both(panel["omitted", 0]) and number_only(panel[0, gain])
                    options = {"omitted": panel["omitted", 0], "fitted": panel[0, gain],
                               "frozen": panel[angle, gain], "mirror": panel[mirror, gain]}
                    row["wordings"][name] = {
                        "repeated_failure": repeated,
                        "clean_eligible": eligible,
                        "omission_both_correct": both(options["omitted"]),
                        "frozen_repairs_failure": repeated and both(options["frozen"]),
                        "mirror_repairs_failure": repeated and both(options["mirror"]),
                        "answers": {choice: {task: point[task]["greedy_text"].strip() for task in TASKS}
                                    for choice, point in options.items()},
                    }
                    by_wording[name].update({
                        "original_failures": 1, "clean_eligible": int(eligible), "repeated_failures": int(repeated),
                        "frozen_recovers": int(repeated and both(panel[angle, gain])),
                        "mirror_recovers": int(repeated and both(panel[mirror, gain])),
                    })
            require(seen == by_wording.keys(), "Missing wording")
            transfer_rows.extend(rows.values())
    paraphrases = PUBLISHED_ANGLE_WORDINGS[1:]
    matched = [row for row in transfer_rows if all(row["wordings"][w]["repeated_failure"] for w in paraphrases)]
    joint = {
        "paraphrases": paraphrases,
        "matched_failure_settings": len(matched),
        "frozen_repairs_both_paraphrases": sum(
            all(row["wordings"][w]["frozen_repairs_failure"] for w in paraphrases) for row in matched
        ),
        "mirror_repairs_both_paraphrases": sum(
            all(row["wordings"][w]["mirror_repairs_failure"] for w in paraphrases) for row in matched
        ),
        "frozen_repairs_one_paraphrase": sum(
            sum(row["wordings"][w]["frozen_repairs_failure"] for w in paraphrases) == 1 for row in matched
        ),
    }
    return {"totals": dict(totals), "wordings": by_wording, "selections": recovery_angles,
            "october_to_april": curves, "discovery_scope": discovery, "wording_settings": transfer_rows,
            "joint_paraphrase_recovery": joint}


def cell(panel, case_id, source_strength, target_strength):
    case = next(case for case in panel["cases"] if case["id"] == case_id)
    row = next(row for row in case["rows"] if row["source_strength"] == source_strength)
    return next(point for point in row["cells"] if point["alpha"] == target_strength)


def worked_condition_name(study):
    return "worked_examples" if "qwen_coordinate_grid" in study else "reordered_examples"


def dose_protocol_checks(studies):
    result = {}
    for study in studies:
        name = worked_condition_name(study)
        bare, worked = (study["conditions"][key] for key in ("published", name))
        checks = {
            "clean_counts": {
                label: sum(row["target_hit"] for tasks in condition["clean_baselines"].values()
                           for row in tasks.values())
                for label, condition in (("bare", bare), ("worked", worked))
            },
            "dose_counts": [
                {task: sum(next(row for row in case["doses"] if row["alpha"] == dose)[task]["target_hit"]
                           for case in worked["cases"])
                 for task in TASKS}
                for dose in (1, 2)
            ],
        }
        if "four_attributes" in study:
            four = study["four_attributes"]
            checks["next_month"] = {}
            for label, block in (("final_token", four), ("whole_query", four["whole_query_control"])):
                answers = [(case["target"], row["next_month"]) for case in block["cases"] for row in case["doses"]]
                checks["next_month"][label] = {
                    "hits": sum(answer["target_hit"] for _, answer in answers),
                    "settings": len(answers),
                    "source_successor": sum(answer["source_hit"] for _, answer in answers),
                    "target_month_itself": sum(answer["greedy_text"].strip().casefold() == month.casefold()
                                               for month, answer in answers),
                }
        result[study["model"]] = checks
    return result


def same_contrast_example(studies):
    result = {}
    for study in studies:
        if "qwen_coordinate_grid" in study:
            grid = study["qwen_coordinate_grid"]
        else:
            grid = study["coordinate_grid"]["wordings"][WORDING_REFERENCE]
        result[study["model"]] = [
            {task: point[task]["greedy_text"].strip() for task in TASKS}
            for point in (cell(grid, "july-to-february", *setting) for setting in ((2, 2), (3, 1)))
        ]
    return result


def held_month_results(studies):
    panels = [study["held_month_grid"] for study in studies]
    case_ids = {case["id"] for case in panels[0]["cases"]}
    require(all({case["id"] for case in panel["cases"]} == case_ids for panel in panels),
            "Different held month directions")
    common = set.intersection(*(set(m for m, answers in panel["clean_baselines"].items() if both(answers))
                                for panel in panels))
    eligible = [case for case in panels[0]["cases"] if {case["source"], case["target"]} <= common]
    matches = {}
    for comparison in (((2, 2), (3, 1)), ((3, 2), (2, 3))):
        before, after = comparison
        key = f"{before[0]}/{before[1]} to {after[0]}/{after[1]}"
        matches[key] = sum(
            all(both(cell(panel, case["id"], *before)) and number_only(cell(panel, case["id"], *after))
                for panel in panels)
            for case in eligible
        )
    december = {}
    for study, panel in zip(studies, panels, strict=True):
        december[study["model"]] = [
            {task: cell(panel, "december-to-november", *setting)[task]["greedy_text"].strip() for task in TASKS}
            for setting in ((3, 2), (2, 3))
        ]
    return {"eligible": [case["id"] for case in eligible], "shared_matches": matches,
            "december_to_november": december}


def inspect_case(data_dir, case_id, short_model):
    published, studies = load(data_dir)
    months = next(row for row in published["categories"] if row["id"] == "months")
    source = next((row for row in months["alpha1_pairs"]
                   if f"{row['source']}-to-{row['target']}".lower() == case_id), None)
    panels = ("published_month_components", "published_month_norm_controls", "published_month_angle_sweep",
              "published_month_angle_transfer", "held_month_grid", "four_attributes", "qwen_coordinate_grid")
    held_controls = ("held_month_wording", "held_month_final_block_sites", "held_month_coordinate_components")
    models = {}
    for study in studies:
        model = study["model"]
        if short_model != "all" and study["id"] != MODEL_STUDIES[short_model]:
            continue
        records = {}
        for label, view in ((key, study.get(key, {})) for key in panels):
            matches = [case for case in view.get("cases", [])
                       if case.get("id", case.get("case_id")) == case_id]
            if matches:
                records[label] = matches
        for label in held_controls:
            matches = [{"wording": wording["id"], **case}
                       for wording in study.get(label, {}).get("wordings", [])
                       for case in wording["swaps"] if case["id"] == case_id]
            if matches:
                records[label] = matches
        smol_grid = study.get("coordinate_grid", {}).get("wordings", {}).get(WORDING_REFERENCE, {})
        matches = [case for case in smol_grid.get("cases", []) if case["id"] == case_id]
        if matches:
            records["coordinate_grid"] = matches
        formats = {}
        for name, condition in study["conditions"].items():
            match = next((case for case in condition["cases"] if case["id"] == case_id), None)
            if match:
                formats[name] = match
        if records or formats:
            models[model] = {"revision": study["revision"], "sources": study["sources"],
                             "dose_curves": formats, "controls": records}
            if "held_month_grid" in records:
                case, = records["held_month_grid"]
                clean = study["held_month_grid"]["clean_baselines"]
                models[model]["held_month_clean_baselines"] = {case[key]: clean[case[key]] for key in ("source", "target")}
    require(source is not None or models, f"Unknown case: {case_id}")
    return {"id": case_id, "published_claude_original_strength": source, "open_model_measurements": models}


def same_size_controls(studies):
    totals = {kind: Counter(trials=0, number_retained=0, number_only=0) for kind in ("in_plane", "off_plane")}
    fit_failures = []
    for study in studies:
        panel = study["published_month_norm_controls"]
        for case in panel["cases"]:
            for context in case["contexts"]:
                points = indexed(context)
                for gain in (0.5, 1.0):
                    fitted = points["fitted", gain]
                    if not both(points["omitted", 0]) or not number_only(fitted):
                        continue
                    fit_failures.append({"model": study["model"], "id": case["id"],
                                         "background_mask": context["background_mask"], "gain": gain})
                    for (direction, dose), control in points.items():
                        if dose != gain or direction == "fitted":
                            continue
                        kind = "in_plane" if direction.startswith("in_plane") else "off_plane"
                        for task in TASKS:
                            row, at_fit = control[task], fitted[task]
                            require(isclose(row["applied_norm"], at_fit["applied_norm"], rel_tol=2e-5, abs_tol=2e-5),
                                    f"Norm control differs on {case['id']}/{task}")
                            plane = row["applied_plane_norm"]
                            require(isclose(plane, row["applied_norm"] if kind == "in_plane" else 0,
                                            rel_tol=2e-5, abs_tol=2e-5), "Control plane differs")
                        totals[kind].update({"trials": 1, "number_retained": int(control["number"]["target_hit"]),
                                             "number_only": int(number_only(control))})
    return {"fitted_failures": fit_failures, "controls": totals}


def four_function_witness(studies):
    study = next(study for study in studies if "four_attributes" in study)
    panel = study["four_attributes"]
    reference = study["conditions"][panel["reference_condition"]]
    require(digest(encode(reference)) == panel["reference_sha256"], "Four-function prompts differ from their reference")
    pair = "february-to-july"
    curves = [next(case["doses"] for case in selected["cases"] if case["id"] == pair)
              for selected in (reference, panel)]
    rows = {}
    for strength in (2, 1.25):
        reads = {}
        for curve, tasks in zip(curves, (TASKS, ("season", "next_month")), strict=True):
            point = next(row for row in curve if row["alpha"] == strength)
            reads.update({task: {"answer": point[task]["greedy_text"].strip(), "hit": point[task]["target_hit"]}
                          for task in tasks})
        rows[strength] = reads
    return {"id": pair, "model": study["model"], "late_strengths": rows}


def angle_scoring_audit(studies):
    results = {}
    for label, view, axis in (
        ("discovery", "published_month_angle_sweep", "contexts"),
        ("wording_transfer", "published_month_angle_transfer", "wordings"),
    ):
        counts = Counter(answers=0, disagreements=0)
        for study in studies:
            for case in study[view]["cases"]:
                for panel in case[axis]:
                    for point in panel["points"]:
                        for task in TASKS:
                            answer = point[task]
                            counts["answers"] += 1
                            counts["disagreements"] += answer["target_hit"] != (answer["target_answer_rank"] == 1)
        results[label] = counts
    return results


def summarize(data_dir):
    published, studies = load(data_dir)
    months = next(category for category in published["categories"] if category["id"] == "months")
    functions = {row["function"]: (row["alpha1_hits"], row["alpha2_hits"]) for row in months["functions"]}
    n = months["pair_count"]
    number, holiday = functions["number"], functions["holiday"]
    require(holiday[0] == n, "Bound uses an all-correct holiday baseline")
    lost = holiday[0] - holiday[1]
    bound = [max(0, number[1] - number[0] + lost - n), min(number[1], n - number[0], lost)]
    return {
        "published": {"overall": published["published_counts"], "month_pairs": n, "hits": functions,
                      "number_gain_and_holiday_loss": bound,
                      "joint_number_holiday": {
                          "original_strength": number[0],
                          "double_strength_bounds": [max(0, number[1] + holiday[1] - n), min(number[1], holiday[1])],
                      }},
        "open_models": angle_results(studies), "held_months": held_month_results(studies),
        "july_to_february_fixed_contrast": same_contrast_example(studies),
        "open_model_protocol_checks": dose_protocol_checks(studies),
        "same_size_controls": same_size_controls(studies),
        "four_function_witness": four_function_witness(studies),
        "angle_scoring_audit": angle_scoring_audit(studies),
    }


def print_summary(result):
    published, replay, held = (result[key] for key in ("published", "open_models", "held_months"))
    lower, upper = published["number_gain_and_holiday_loss"]
    print(f"Anthropic: {lower}–{upper} of {published['month_pairs']} directions gained the number and lost the holiday.")
    joint = published["joint_number_holiday"]
    low, high = joint["double_strength_bounds"]
    print(f"  Both answers correct: {joint['original_strength']} at original strength, "
          f"{low}–{high} at double strength.")
    counts = replay["totals"]
    print(f"Open models: {counts['recovered_at_some_angle']}/{counts['fitted_losses']} original failures "
          f"had a recovery in {counts['sweeps']} sampled angle sweeps.")
    for name, row in replay["wordings"].items():
        print(f"  {name}: frozen {row['frozen_recovers']}/{row['repeated_failures']}, "
              f"mirror {row['mirror_recovers']}/{row['repeated_failures']} among repeated failures")
    paired = replay["joint_paraphrase_recovery"]
    print(f"Both paraphrases: frozen {paired['frozen_repairs_both_paraphrases']}/"
          f"{paired['matched_failure_settings']}, mirror {paired['mirror_repairs_both_paraphrases']}/"
          f"{paired['matched_failure_settings']} among the same repeated failures.")
    print(f"Additional months: {len(held['eligible'])} jointly eligible directions, "
          f"shared fixed-setting recoveries {list(held['shared_matches'].values())}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="Verify the archive and recompute its headline results.")
    report.add_argument("--data-dir", type=Path, default=Path("data"))
    report.add_argument("--json", action="store_true")
    counts = commands.add_parser("rebuild-published", help="Recompute Anthropic's aggregate and direction-level data.")
    counts.add_argument("--cache-dir", type=Path, required=True)
    counts.add_argument("--fetch", action="store_true")
    output = counts.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path)
    output.add_argument("--check", type=Path)
    models = commands.add_parser("fetch-models", help="Download and verify the model files for CPU replay.")
    models.add_argument("--scratch-dir", type=Path, required=True)
    models.add_argument("--model", choices=["qwen05", "smol360", "all"], default="all")
    cases = commands.add_parser("case", help="Read prompts and outcomes for one directed swap.")
    cases.add_argument("case_id")
    cases.add_argument("--data-dir", type=Path, default=Path("data"))
    cases.add_argument("--model", choices=("all", "qwen05", "smol360"), default="all")
    run = commands.add_parser("reproduce", help="Rerun the wording-transfer panel on CPU and verify its readouts.")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--scratch-dir", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", choices=("all", "qwen05", "smol360"), default="all")
    run.add_argument("--fetch", action="store_true")
    run.add_argument("--refit-angles", action="store_true", help="Also remeasure the discovery sweep before rewording.")
    circuit = commands.add_parser("circuit-diff", help="Recheck both answer ratios in the published dose table.")
    circuit.add_argument("--data-dir", type=Path, default=Path("data"))
    facts = commands.add_parser("fact-control", help="Audit archived factual-swap vectors and outcomes.")
    facts.add_argument("--case", dest="fact_case")
    facts.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        if args.command == "report":
            result = summarize(args.data_dir)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print_summary(result)
        elif args.command == "rebuild-published":
            raw = encode(rebuild(args.cache_dir, args.fetch))
            if args.check:
                require(args.check.read_bytes() == raw, "Published counts differ")
                print(f"Verified {args.check}")
            else:
                atomic_write(args.output, raw)
        elif args.command == "circuit-diff":
            print(json.dumps(audit_circuit_diff(args.data_dir), indent=2))
        elif args.command == "fact-control":
            print(json.dumps(audit_fact_control(args.data_dir, args.fact_case), indent=2))
        elif args.command == "case":
            print(json.dumps(inspect_case(args.data_dir, args.case_id, args.model), indent=2))
        elif args.command == "reproduce":
            require(not args.output.resolve().is_relative_to(args.data_dir.resolve()),
                    "Write replay results outside the released data directory.")
            _, studies = load(args.data_dir)
            for model, panels, identical in reproduce(studies, args.scratch_dir, args.cache_dir, args.fetch,
                                                     args.model, args.output, refit_angles=args.refit_angles):
                print(f"{model}: verified paired readouts {panels}, byte-identical study={identical}")
            print(f"Wrote verified CPU replay to {args.output}")
        else:
            chosen = ("qwen05", "smol360") if args.model == "all" else (args.model,)
            for receipt in fetch_models(args.scratch_dir, chosen):
                print(f"Verified {receipt['path']} ({receipt['bytes']:,} bytes)")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
