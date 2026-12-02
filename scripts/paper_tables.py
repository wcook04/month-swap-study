"""Write the paper tables from the verified measurement archive."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from month_swap.report import load, summarize
from figure_data import figure_outputs


def october_april_curve(replay):
    return next(curve for curve in replay["october_to_april"]
                   if curve["model"] == "Qwen/Qwen2.5-0.5B" and curve["background_mask"] == 4 and curve["gain"] == 1)


def tables(report):
    published = report["published"]["hits"]
    replay = report["open_models"]
    labels = {"season": "Season", "number": "Month number", "holiday": "Holiday", "next_month": "Next month"}
    published_rows = [
        fr"{label} & {published[key][0]}/12 & {published[key][1]}/12 \\"
        for key, label in labels.items()
    ]

    witness = october_april_curve(replay)
    groups = []
    for point in witness["points"]:
        pair = tuple(point[task]["greedy_text"].strip() for task in ("number", "holiday"))
        if not groups or groups[-1][1] != pair:
            groups.append(([], pair))
        groups[-1][0].append(point["direction"])
    witness_rows = [
        fr"{', '.join(map(str, angles))} & {number} & {holiday} \\"
        for angles, (number, holiday) in groups
    ]

    names = {"original": "Original (selection)", "starting_main": "Starting with January / main holiday",
             "counting_major": "Counting the months / major holiday"}
    transfer_rows = []
    for key, name in names.items():
        row = replay["wordings"][key]
        trials = row["repeated_failures"]
        transfer_rows.append(fr"{name} & {trials}/{row['original_failures']} & "
                             fr"{row['frozen_recovers']}/{trials} & {row['mirror_recovers']}/{trials} \\")
    joint = replay["joint_paraphrase_recovery"]
    matches = joint["matched_failure_settings"]
    original = replay["wordings"]["original"]["original_failures"]
    transfer_rows.append(fr"Both paraphrases (matched settings) & {matches}/{original} & "
                         fr"{joint['frozen_repairs_both_paraphrases']}/{matches} & "
                         fr"{joint['mirror_repairs_both_paraphrases']}/{matches} \\")
    return {"published-rows.tex": published_rows, "angle-rows.tex": witness_rows, "transfer-rows.tex": transfer_rows}


def paper_csvs(report):
    published = report["published"]
    counts = [{"function": name, "directions": published["month_pairs"],
               "original_hits": pair[0], "double_hits": pair[1]}
              for name, pair in published["hits"].items()]
    replay = report["open_models"]
    angles = []
    for point in october_april_curve(replay)["points"]:
        number, holiday = point["number"], point["holiday"]
        angles.append({
            "angle_deg": point["direction"], "number": number["greedy_text"].strip(),
            "holiday": holiday["greedy_text"].strip(), "number_target_rank": number["target_answer_rank"],
            "holiday_target_rank": holiday["target_answer_rank"],
            "april_minus_easter_logit": holiday["month_minus_answer_logit"],
            "number_edit_norm": number["applied_norm"], "holiday_edit_norm": holiday["applied_norm"],
        })
    transfer = []
    for case in replay["wording_settings"]:
        for wording, outcome in case["wordings"].items():
            row = {k: case[k] for k in ("model", "case_id", "background_mask", "gain", "frozen_angle", "mirror_angle")}
            row.update(wording=wording, repeated_failure=outcome["repeated_failure"],
                       frozen_repairs=outcome["frozen_repairs_failure"], mirror_repairs=outcome["mirror_repairs_failure"])
            for arm, tasks in outcome["answers"].items():
                for task, answer in tasks.items():
                    row[f"{arm}_{task}"] = answer
            transfer.append(row)
    return {"table-1-month-counts.csv": counts, "table-2-october-april.csv": angles,
            "table-3-wording-transfer.csv": transfer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = summarize(root / "data")
    outputs = {}
    for name, rows in tables(report).items():
        outputs[root / "paper" / "tables" / name] = (
            "% Generated from the verified archive by scripts/paper_tables.py.\n"
            + "\n".join(rows) + "\n\\bottomrule\n"
        )
    csvs = paper_csvs(report)
    _, studies = load(root / "data")
    figure_csvs, measurements = figure_outputs(report, studies, csvs["table-2-october-april.csv"])
    csvs.update(figure_csvs)
    outputs[root / "paper/figures/measurements.tex"] = measurements
    for name, rows in csvs.items():
        buf = StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        outputs[root / "results" / name] = buf.getvalue()
    for path, rendered in outputs.items():
        if args.check:
            if path.read_text() != rendered:
                parser.exit(1, f"Stale paper output: {path.name}\n")
        else:
            path.write_text(rendered)


if __name__ == "__main__":
    main()
