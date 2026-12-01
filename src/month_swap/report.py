"""Recompute the paper's results from the released numeric records."""

import argparse
from collections import Counter
import json
from math import cos, isclose, radians, sin
from pathlib import Path

from .published import rebuild
from .replay import TASKS, WORDING_REFERENCE, frozen_recovery_angles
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
    totals, curves, recovery_angles = Counter(), [], []
    by_wording = {name: Counter() for name in ("original", "starting_main", "counting_major")}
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
            seen = set()
            for wording in case["wordings"]:
                name = wording["wording"]
                require(name not in seen, "Duplicate wording")
                seen.add(name)
                panel = indexed(wording)
                clean = transfer["clean_baselines"][name]
                eligible = all(both(clean[case[key]]) for key in ("source", "target"))
                for gain in (0.5, 1.0):
                    if not both(prior["omitted", 0]) or not number_only(prior[0, gain]):
                        continue
                    for rotation in (0, angle, mirror):
                        validate_norm(panel[rotation, gain], panel[0, gain], rotation)
                    repeated = eligible and both(panel["omitted", 0]) and number_only(panel[0, gain])
                    by_wording[name].update({
                        "original_failures": 1, "clean_eligible": int(eligible), "repeated_failures": int(repeated),
                        "frozen_recovers": int(repeated and both(panel[angle, gain])),
                        "mirror_recovers": int(repeated and both(panel[mirror, gain])),
                    })
            require(seen == by_wording.keys(), "Missing wording")
    return {"totals": dict(totals), "wordings": by_wording, "selections": recovery_angles,
            "october_to_april": curves}


def cell(panel, case_id, source_strength, target_strength):
    case = next(case for case in panel["cases"] if case["id"] == case_id)
    row = next(row for row in case["rows"] if row["source_strength"] == source_strength)
    return next(point for point in row["cells"] if point["alpha"] == target_strength)


def dose_protocol_checks(studies):
    result = {}
    for study in studies:
        name = "worked_examples" if "qwen_coordinate_grid" in study else "reordered_examples"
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
                hits = [row["next_month"]["target_hit"] for case in block["cases"] for row in case["doses"]]
                checks["next_month"][label] = {"hits": sum(hits), "settings": len(hits)}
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
                      "number_gain_and_holiday_loss": bound},
        "open_models": angle_results(studies), "held_months": held_month_results(studies),
        "july_to_february_fixed_contrast": same_contrast_example(studies),
        "open_model_protocol_checks": dose_protocol_checks(studies),
    }


def print_summary(result):
    published, replay, held = (result[key] for key in ("published", "open_models", "held_months"))
    lower, upper = published["number_gain_and_holiday_loss"]
    print(f"Anthropic: {lower}–{upper} of {published['month_pairs']} directions gained the number and lost the holiday.")
    counts = replay["totals"]
    print(f"Open models: {counts['recovered_at_some_angle']}/{counts['fitted_losses']} original failures "
          f"had a recovery in {counts['sweeps']} sampled angle sweeps.")
    for name, row in replay["wordings"].items():
        print(f"  {name}: frozen {row['frozen_recovers']}/{row['repeated_failures']}, "
              f"mirror {row['mirror_recovers']}/{row['repeated_failures']} among repeated failures")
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
        else:
            chosen = ("qwen05", "smol360") if args.model == "all" else (args.model,)
            for receipt in fetch_models(args.scratch_dir, chosen):
                print(f"Verified {receipt['path']} ({receipt['bytes']:,} bytes)")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
