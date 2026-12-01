"""Write the paper tables from the verified measurement archive."""

import argparse
from pathlib import Path

from month_swap.report import summarize


def tables(report):
    published = report["published"]["hits"]
    replay = report["open_models"]
    labels = {"season": "Season", "number": "Month number", "holiday": "Holiday", "next_month": "Next month"}
    published_rows = [
        fr"{label} & {published[key][0]}/12 & {published[key][1]}/12 \\"
        for key, label in labels.items()
    ]

    witness = next(curve for curve in replay["october_to_april"]
                   if curve["model"] == "Qwen/Qwen2.5-0.5B" and curve["background_mask"] == 4 and curve["gain"] == 1)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name, rows in tables(summarize(root / "data")).items():
        path = root / "paper" / name
        rendered = "% Generated from the verified archive by scripts/paper_tables.py.\n" + "\n".join(rows) + "\n\\bottomrule\n"
        if args.check:
            if path.read_text() != rendered:
                parser.exit(1, f"Stale paper table: {path.name}\n")
        else:
            path.write_text(rendered)


if __name__ == "__main__":
    main()
