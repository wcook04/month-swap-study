"""Write the paper tables from the verified measurement archive."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from month_swap.report import load, summarize
from figure_data import figure_outputs
from shared_prefix import PRIMARY_ARMS, QUESTIONS, RANDOM_ARMS, read_archive, summary_rows
from month_swap.sources import MODELS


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
    prefix_rows = read_archive(root)
    prefix_summary = list(summary_rows(prefix_rows))
    csvs["shared-prefix.csv"] = prefix_summary
    table = {(r["arm"], r["model"], r["question"]): r for r in prefix_summary}
    arms = [(label, [arm]) for label, arm in zip(
        ("Unedited source", "Natural donor", "Donor in lens plane", "Donor outside lens plane",
         "Lens swap, one block", "Lens swap, full band"), PRIMARY_ARMS, strict=True)]
    arms.extend((("Plane at donor length", ["plane_at_donor_norm"]),
                 ("Remainder at plane length", ["complement_at_plane_norm"]),
                 ("Random outside plane (four seeds)", RANDOM_ARMS)))
    lines = []
    for label, members in arms:
        if members == ["plane_at_donor_norm"]:
            lines.append(r"\midrule")
        scores = []
        for model, _, _ in MODELS.values():
            for question in QUESTIONS:
                cells = [table[arm, model, question] for arm in members]
                wins = sum(r["eligible_wins"] for r in cells)
                eligible = sum(r["eligible_pairs"] for r in cells)
                scores.append(f"{wins}/{eligible}" if eligible else "--")
        lines.append(" & ".join([label, *scores]) + r" \\")
    outputs[root / "paper/tables/prefix-rows.tex"] = "% Generated by scripts/paper_tables.py.\n" + "\n".join(lines) + "\n\\bottomrule\n"
    _, studies = load(root / "data")
    figure_csvs, measurements = figure_outputs(report, studies, csvs["table-2-october-april.csv"])
    csvs.update(figure_csvs)
    witness = next(row for row in prefix_rows if row["model"] == "Qwen/Qwen2.5-0.5B"
                   and row["source"] == "October" and row["target"] == "July"
                   and row["question"] == "number" and row["arm"] == "donor")
    fraction = float(witness["donor_plane_norm"]) / float(witness["donor_norm"])
    measurements += rf"\newcommand{{\prefixPlaneFraction}}{{{fraction:.8f}}}" + "\n"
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
