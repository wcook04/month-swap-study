"""Build the CSV tables linked from the README using the checked measurement archives."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from month_swap.fact_control import ARMS, load_fact_control
from month_swap.report import load


def month_rows(studies):
    for study in studies:
        for panel, section, subgroups in (
            ("discovery", "published_month_angle_sweep", "contexts"),
            ("transfer", "published_month_angle_transfer", "wordings"),
        ):
            for case in study[section]["cases"]:
                for group in case[subgroups]:
                    for point in group["points"]:
                        number, holiday = point["number"], point["holiday"]
                        yield {
                            "panel": panel, "model": study["model"],
                            "swap": case.get("id") or case["case_id"],
                            "background_mask": group.get("background_mask", case.get("background_mask")),
                            "wording": group.get("wording", "original"),
                            "gain": point["gain"], "angle_deg": point["direction"],
                            "number_output": number["greedy_text"].strip(),
                            "holiday_output": holiday["greedy_text"].strip(),
                            "number_target_rank": number["target_answer_rank"],
                            "holiday_target_rank": holiday["target_answer_rank"],
                            "number_edit_norm": number["applied_norm"],
                            "holiday_edit_norm": holiday["applied_norm"],
                        }


def fact_rows(cases):
    for case in cases:
        row = {"case": case["id"], "donor_answer": case["donor_answer"],
               "recipient_answer": case["recipient_answer"]}
        for arm in ARMS:
            run = case["runs"][arm]
            row[f"{arm}_donor_hit"] = int(run["donor_hit"])
            row[f"{arm}_first_token"] = repr(run["first_token"])
        yield row


def render(rows):
    stream = StringIO(newline="")
    rows = iter(rows)
    first = next(rows)
    writer = csv.DictWriter(stream, fieldnames=first.keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    _, studies = load(data)
    facts, _ = load_fact_control(data)
    for name, rows in (("month-angles.csv", month_rows(studies)), ("fact-cases.csv", fact_rows(facts["cases"]))):
        path = root / "results" / name
        content = render(rows)
        if args.check:
            if not path.exists() or path.read_bytes() != content:
                parser.exit(1, f"Stale reader table: {path.name}\n")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)


if __name__ == "__main__":
    main()
