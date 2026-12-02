"""Write the paper tables from the verified measurement archive."""

import argparse
import csv
import json
from io import StringIO
from math import ceil, floor, hypot, sqrt
from statistics import median
from pathlib import Path

from month_swap.report import load, summarize
from figure_data import figure_outputs
from weekday_figures import evidence as weekday_evidence
from row_order import archive_rows as order_archive
from transfer_failures import transfer_rows
from shared_prefix import PRIMARY_ARMS, QUESTIONS, RANDOM_ARMS, read_archive, summary_rows
from month_swap.sources import MODELS, file_digest, require
from context_codes import archive_rows as weekday_archive
from prefix_matching import IMPORTED, MATCHED, archive_rows as matching_archive
from prefix_transfer import clean_eligible, designated_hit
from prefix_transfer import archive_rows as cue_archive, summary_rows as cue_summary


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


def cue_table(summary):
    """Pool the four model/format panels, preserving each branch's eligible denominator."""
    labels = {
        "source": "Unedited source",
        "within_donor": "Within-format donor",
        "lens_projection": "Donor in lens plane",
        "lens_complement": "Donor outside lens plane",
        "lens_projection_at_donor_norm": "Lens projection at donor length",
        "cross_format_delta": "Donor change from other format",
        "cross_format_pca2_projection": "Projection into other format's PCA plane",
        "random2_projection_seed0": "Projection into random plane",
    }
    lines = ["% Generated by scripts/paper_tables.py from data/prefix-transfer.csv."]
    for arm, label in labels.items():
        counts = []
        for question in ("report", "number", "holiday", "successor", "all_four"):
            cells = [row for row in summary if row["arm"] == arm and row["question"] == question]
            if len(cells) != 4:
                raise ValueError(f"Expected four model and format panels for {arm}, {question}")
            wins = sum(row["eligible_wins"] for row in cells)
            eligible = sum(row["eligible_pairs"] for row in cells)
            counts.append(f"{wins}/{eligible}")
        lines.append(" & ".join([label, *counts]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", ""])


def paired_outcome_rows(summary):
    """Count outcomes on the same clean-eligible naming and successor branches."""
    arms = ("within_donor", "lens_projection", "lens_complement",
            "lens_projection_at_donor_norm", "cross_format_delta", "cross_format_pca2_projection")
    rows = [r"\newcommand{\pairedOutcomeRows}{%"]
    for index, arm in enumerate(arms):
        cells = [row for row in summary if row["arm"] == arm and row["question"] == "report_and_successor"]
        total = sum(row["eligible_pairs"] for row in cells)
        both = sum(row["eligible_wins"] for row in cells)
        name = sum(row["eligible_report_only"] for row in cells)
        successor = sum(row["eligible_successor_only"] for row in cells)
        neither = total - both - name - successor
        rows.append(rf"\pairedOutcomeRow{{{index}}}{{{both}}}{{{name}}}{{{successor}}}{{{neither}}}%")
    return "\n".join([*rows, "}", ""])


def failure_margin_rows(rows):
    """Show every imported edit that names its target but misses its eligible successor."""
    missed = []
    for case in transfer_rows(rows):
        if not (case["name_clean_eligible"] and case["successor_clean_eligible"]):
            continue
        if case["name_winner_id"] != case["name_designated_target_id"] or case["successor_target_rank"] == 1:
            continue
        model = "Qwen" if case["model"].startswith("Qwen/") else "SmolLM2"
        form = "full" if case["recipient_format"] == "full_name" else "abbr."
        missed.append((case["successor_target_deficit"], f"{model}, {form}", case["source"], case["target"],
                       case["successor_winner"].strip(), case["successor_designated_target"], case["successor_target_rank"]))
    lines = [r"\newcommand{\failureMarginRows}{%"]
    for i, (gap, label, source, target, winner, correct, rank) in enumerate(sorted(missed)):
        lines.append(rf"\failureMarginRow{{{i}}}{{{label}}}{{{source}}}{{{target}}}{{{winner}}}{{{correct}}}{{{gap:.3f}}}{{{rank}}}%")
    return "\n".join([*lines, "}", ""])


def conflict_figure(archive):
    """Count edited tokens only where the two natural target winners differ."""
    by_prefix = {(r["model"], r["recipient_format"], r["source"], r["target"]): r
                 for r in transfer_rows(archive)}
    conflicts = []
    labels = ("name", "number", "holiday", "successor")
    for (model, form, source, target), recipient in by_prefix.items():
        donor = by_prefix[model, recipient["donor_format"], source, target]
        for branch in labels:
            clean = f"{branch}_clean_target_winner"
            d, r = donor[clean + "_id"], recipient[clean + "_id"]
            if d == r:
                continue
            w = recipient[f"{branch}_winner_id"]
            which = "donor" if w == d else "recipient" if w == r else "neither"
            conflicts.append({
                "model": model, "recipient_format": form, "source": source, "target": target,
                "question": branch, "donor_target_token": donor[clean].strip(),
                "recipient_target_token": recipient[clean].strip(),
                "edited_token": recipient[f"{branch}_winner"].strip(), "agrees_with": which,
                "recipient_clean_eligible": recipient[f"{branch}_clean_eligible"],
                "benchmark_token": recipient[f"{branch}_designated_target"],
            })
    lines = [r"\newcommand{\conflictRows}{%"]
    for n, branch in enumerate(labels[1:]):
        rows = [row for row in conflicts if row["question"] == branch]
        counts = [sum(row["agrees_with"] == side for row in rows) for side in ("donor", "recipient", "neither")]
        lines.append(r"\contextConflictRow" + "".join(
            f"{{{arg}}}" for arg in (n, branch.title(), *counts)) + "%")
    return "\n".join([*lines, "}", ""]), conflicts


def geometry_figure(rows):
    """Draw each edit in its own plane with the recipient donor, normalized to length one."""
    chosen = {r["arm"]: r for r in rows if
              (r["model"], r["context"], r["source"], r["target"], r["question"]) ==
              ("Qwen/Qwen2.5-0.5B", "full_name", "February", "October", "report")}
    lens, pca = chosen["lens_projection"], chosen["cross_format_pca2_projection"]
    donor_norm = float(lens["within_donor_norm"])
    radius = float(pca["applied_norm"]) / donor_norm
    lines = [rf"\newcommand{{\geometryRadius}}{{{radius:.3f}}}", r"\newcommand{\geometryPanels}{%"]
    for idx, (name, row) in enumerate((("Lens", lens), ("PCA", pca))):
        cosine = float(row["applied_norm"]) / donor_norm
        x, y = radius * cosine, radius * sqrt(1 - cosine**2)
        residual = hypot(1 - x, y)
        lines.append(rf"\geometryPanel{{{idx}}}{{{name}}}{{{x:.7f}}}{{{y:.7f}}}{{{residual:.3f}}}%")
    return "\n".join([*lines, "}", ""])


def weekday_figure(rows):
    case = {r["question"]: r for r in rows if
            (r["model"], r["context"], r["source"], r["target"], r["arm"]) ==
            ("Qwen/Qwen2.5-0.5B", "A", "Monday", "Tuesday", "imported_context")}
    prior = case["pre_code"]
    lines = []
    for macro, field in (("weekdayPreSource", "recipient_pre_source_code"), ("weekdayPreTarget", "recipient_pre_target_code"),
                         ("weekdayDonorSource", "donor_pre_source_code"), ("weekdayDonorTarget", "donor_pre_target_code")):
        lines.append(rf"\newcommand{{\{macro}}}{{{prior[field]}}}")
    lines.append(r"\newcommand{\weekdayExampleRows}{%")
    for i, (q, label) in enumerate((("report", "Name the chosen day"), ("pre_code", "Read the first chart (A)"),
                                    ("post_c", "Append chart C, then ask for its color"),
                                    ("post_d", "Append chart D, then ask for its color"))):
        if q in ("post_c", "post_d"):
            label = f"Append chart {case[q]['post_context']} (Tuesday = {case[q]['target_answer'].strip()})"
        lines.append(rf"\weekdayExampleRow{{{i}}}{{{label}}}{{{case[q]['winner'].strip()}}}%")
    return "\n".join([*lines, "}", ""])


def dose_figure(matching, roots):
    """Reproduce the dose curve and all measured matches for one stated case."""
    def case(r):
        return (r["model"], r["context"], r["source"], r["target"]) == (
            "HuggingFaceTB/SmolLM2-360M", "full_name", "February", "October")
    panels = {r["arm"]: r for r in matching if case(r) and r["question"] == "successor"}
    imported = panels[IMPORTED]
    ref = float(imported["reference_name_gap"])
    grid = json.loads(panels[MATCHED]["grid_name_gaps"])
    def coord(x, y):
        return f"({float(x):.7f},{float(y):.7f})"
    lines = [rf"\newcommand{{\doseGrid}}{{{' '.join(coord(*p) for p in grid)}}}",
             rf"\newcommand{{\doseRef}}{{{ref:.7f}}}"]
    table = [("Imported", ref, imported)]
    markers = []
    probes = dict(grid)
    selected = [r for r in roots if case(r) and r["question"] == "successor" and r["match_status"] == "matched"]
    for row in sorted(selected, key=lambda r: float(r["candidate_dose"])):
        gain, margin = float(row["candidate_dose"]), float(row["candidate_name_gap"])
        probes.update(json.loads(row["bisection_name_gaps"]))
        markers.append(coord(gain, margin))
        table.append((f"Gain {gain:.3f}", margin, row))
    lines.append(rf"\newcommand{{\doseTrace}}{{{' '.join(coord(g, probes[g]) for g in sorted(probes))}}}")
    lines.extend([rf"\newcommand{{\doseMatches}}{{{' '.join(markers)}}}", r"\newcommand{\doseReadoutRows}{%"])
    for i, (label, name, r) in enumerate(table):
        gap = float(r["target_minus_strongest_other_logit"])
        lines.append(rf"\doseReadoutRow{{{i}}}{{{label}}}{{{name:.2f}}}{{{r['winner'].strip()}}}{{{gap:+.2f}}}%")
    return "\n".join([*lines, "}", ""])


def matched_readouts(raw):
    """Emit matched successor points and a table of the two equal-norm comparisons."""
    prefix_key = ("model", "context", "source", "target")
    successors = {}
    for row in raw:
        if row["question"] == "successor" and row["arm"] in (IMPORTED, MATCHED):
            key = tuple(row[k] for k in prefix_key)
            successors.setdefault(key, {})[row["arm"]] = row
    points = []
    cases = []
    quadrants = [0, 0, 0, 0]
    for key, arms in successors.items():
        native, imported = arms[MATCHED], arms[IMPORTED]
        included = native["match_status"] == "matched" and clean_eligible(native)
        cases.append({
            **dict(zip(prefix_key, key, strict=True)),
            "match_status": native["match_status"], "clean_successor_eligible": clean_eligible(native),
            "plotted": included, "within_dose": native["multiplier"],
            "within_name_margin": native["candidate_name_gap"] if native["match_status"] == "matched" else "",
            "imported_name_margin": imported["reference_name_gap"],
            "within_successor_token": native["winner"].strip(), "imported_successor_token": imported["winner"].strip(),
            "within_successor_rank": native["target_rank"], "imported_successor_rank": imported["target_rank"],
            "within_successor_margin": native["target_minus_strongest_other_logit"],
            "imported_successor_margin": imported["target_minus_strongest_other_logit"],
        })
        if not included:
            continue
        x, y = (float(r["target_minus_strongest_other_logit"]) for r in (native, imported))
        n_hit, i_hit = designated_hit(native), designated_hit(imported)
        quadrant = {(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}
        quadrants[quadrant[n_hit, i_hit]] += 1
        model = "qwen" if key[0].startswith("Qwen/") else "smollm"
        points.append((x, y, model, int(n_hit != i_hit)))
    coords = [v for x, y, _, _ in points for v in (x, y)]
    if not coords:
        raise ValueError("No eligible matched observations for the successor figure")
    low, high = min(0, min(coords)), max(0, max(coords))
    step = next(scale for scale in (0.25, 0.5, 1, 2, 3, 5, 10, 20, 50, 100) if (high - low) / scale <= 6)
    first, last = min(-1, floor(low / step)), max(1, ceil(high / step))
    ticks = ",".join(f"{i * step:g}" for i in range(first, last + 1))
    lines = [rf"\newcommand{{\matchedExtentLow}}{{{first * step:g}}}",
             rf"\newcommand{{\matchedExtentHigh}}{{{last * step:g}}}",
             rf"\newcommand{{\matchedTicks}}{{{ticks}}}", r"\newcommand{\matchedPoints}{%"]
    for x, y, model, diff in sorted(points, key=lambda pt: pt[3]):
        lines.append(rf"\matchedPoint{{{x:.6f}}}{{{y:.6f}}}{{{model}}}{{{diff}}}%")
    lines.extend(["}", r"\newcommand{\matchedQuadrantCounts}{\matchedQuadrants" +
                  "".join(f"{{{c}}}" for c in quadrants) + "}"])

    worked = next(case for case in cases if
                  (case["model"], case["context"], case["source"], case["target"]) ==
                  ("Qwen/Qwen2.5-0.5B", "full_name", "February", "October"))
    for macro, field in (("workedDose", "within_dose"), ("workedWithinName", "within_name_margin"),
                         ("workedImportedName", "imported_name_margin")):
        lines.append(rf"\newcommand{{\{macro}}}{{{float(worked[field]):.3f}}}")
    for macro, field in (("workedWithinAnswer", "within_successor_token"),
                         ("workedImportedAnswer", "imported_successor_token")):
        lines.append(rf"\newcommand{{\{macro}}}{{{worked[field]}}}")

    labels = {"lens": "Lens", "pca": "PCA", "random": "Random"}
    table = ["% Generated by scripts/paper_tables.py from verified matching measurements."]
    for length in ("lens", "pca"):
        for direction, label in labels.items():
            arm = f"{direction}_at_{length}_length"
            chosen = [r for r in raw if r["arm"] == arm]
            wins = []
            for question in ("report", "number", "holiday", "successor"):
                cells = [r for r in chosen if r["question"] == question and clean_eligible(r)]
                wins.append(f"{sum(map(designated_hit, cells))}/{len(cells)}")
            margin = median(float(r["target_minus_strongest_other_logit"]) for r in chosen if r["question"] == "report")
            table.append(" & ".join([labels[length] if direction == "lens" else "", label, *wins, f"{margin:.2f}"]) + r" \\")
        if length == "lens":
            table.append(r"\midrule")
    table.append(r"\bottomrule")
    return "\n".join([*lines, ""]), "\n".join([*table, ""]), cases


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
    cue_raw = cue_archive()
    cue_counts = list(cue_summary(cue_raw))
    outputs[root / "paper/tables/cue-rows.tex"] = cue_table(cue_counts)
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
    measurements += paired_outcome_rows(cue_counts)
    measurements += failure_margin_rows(cue_raw)
    matching = matching_archive()
    conflicts_tex, csvs["context-conflicts.csv"] = conflict_figure(cue_raw)
    measurements += conflicts_tex
    fixed = weekday_archive()
    measurements += weekday_figure(fixed)
    cache_path = root / "data/cue-cache.csv"
    hashes = json.loads((root / "data/checksums.json").read_bytes())
    require(file_digest(cache_path) == hashes[cache_path.name], "Unexpected cue cache archive")
    with cache_path.open(newline="") as stream:
        weekday_csvs, weekday_tex = weekday_evidence(csvs["context-conflicts.csv"], fixed, order_archive(),
                                                    list(csv.DictReader(stream)))
    csvs.update(weekday_csvs)
    measurements += weekday_tex
    measurements += geometry_figure(cue_raw)
    alternate_path = root / "data/alternative-doses.csv"
    require(file_digest(alternate_path) == hashes[alternate_path.name], "Alternative dose archive hash mismatch")
    with alternate_path.open(newline="") as stream:
        measurements += dose_figure(matching, list(csv.DictReader(stream)))
    matched_plot, length_rows, csvs["matched-successors.csv"] = matched_readouts(matching)
    measurements += matched_plot
    outputs[root / "paper/tables/matched-lengths.tex"] = length_rows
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
