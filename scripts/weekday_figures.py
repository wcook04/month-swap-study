"""Reader tables and plotted observations for the weekday intervention paper."""

from collections import Counter, defaultdict
from math import ceil, floor
from statistics import fmean

from context_codes import DAYS, POST, PRE
from prefix_transfer import clean_eligible, designated_hit, natural_agreement
from row_order import ROLES, role_win


def month_groups(conflicts):
    groups = defaultdict(list)
    for row in conflicts:
        groups[row["model"], row["question"], row["target"]].append(row)
    records = []
    for (model, question, target), items in sorted(groups.items()):
        words = {row["recipient_format"]: row["recipient_target_token"] for row in items}
        counts = Counter(row["agrees_with"] for row in items)
        records.append({
            "model": model, "question": question, "target": target,
            "natural_full_name_answer": words["full_name"], "natural_abbreviation_answer": words["abbreviation"],
            "swap_readouts": len(items), "donor_wins": counts["donor"],
            "recipient_wins": counts["recipient"], "neither": counts["neither"],
        })
    return records


def macro(name, value):
    return rf"\newcommand{{\{name}}}{{{value}}}"


def first_example(fixed):
    case = {(r["arm"], r["question"]): r for r in fixed
            if (r["model"], r["context"], r["source"], r["target"])
            == ("Qwen/Qwen2.5-0.5B", "A", "Thursday", "Monday")}
    lines = [r"\newcommand{\weekdayChartRows}{%"]
    for day in DAYS:
        colors = [chart[day] for chart in (PRE["A"], PRE["B"], POST["C"], POST["D"])]
        lines.append(" & ".join([day, *colors]) + r" \\")
    lines.extend(["}", r"\newcommand{\openingReadouts}{%"])
    for question, label in (("report", "Weekday"), ("pre_code", "Color on A"), ("post_c", "Color on C")):
        words = [case[arm, question]["winner"].strip() for arm in ("no_edit", "clean_target", "imported_context")]
        cells = [r"\textbf{" + word + "}" if word == words[-1] else word for word in words]
        matches = [name for name, word in zip(("source", "target"), words[:2], strict=True) if word == words[-1]]
        cells[-1] += " (" + (" and ".join(matches) or "neither") + ")"
        lines.append(" & ".join([label, *cells]) + r" \\")
    return [*lines, "}"]


def reordered_figure(orders):
    """Select a worked trial by clean eligibility and distinct predictions, before checking its winner."""
    readable = []
    role_labels = {"target": "Target weekday", "source": "Source weekday",
                   "donor_row": "Donor row index", "recipient_row": "Recipient row index"}
    for r in orders:
        if r["arm"] != "imported_context" or r["pre_setting"] == "fixed" or r["four_distinct"] != "True":
            continue
        won = [role for role in ROLES if role_win(r, role)]
        result = {k: r[k] for k in ("model", "context", "pre_setting", "late_setting", "post_context",
                                    "source", "target", "recipient_order", "donor_order", "post_order",
                                    "recipient_target_row", "donor_target_row", "post_target_row")}
        result.update({role + "_color": r[role + "_color"] for role in ROLES})
        result.update(clean_eligible=clean_eligible(r), edited_name=r["name_winner"].strip(), color=r["winner"].strip(),
                      answer_matches=won[0] if won else "other", target_rank=r["target_rank"])
        readable.append(result)
    candidates = sorted((c for c in readable if c["clean_eligible"] and c["model"].startswith("Qwen/")),
                        key=lambda c: tuple(c[k] for k in ("pre_setting", "context", "source", "target", "post_context", "late_setting")))
    case = candidates[0]
    definitions = [macro("order" + tex, case[key]) for tex, key in (
        ("DaySource", "source"), ("DayTarget", "target"), ("RecRow", "recipient_target_row"), ("DonRow", "donor_target_row"),
        ("PostChart", "post_context"), ("Observed", "color"), ("ObservedName", "edited_name"))]
    role_by_color = {case[role + "_color"]: role for role in ROLES}
    definitions.append(r"\newcommand{\orderExampleRows}{%")
    for i, day in enumerate(case["post_order"].split("/"), 1):
        color = POST[case["post_context"]][day]
        definitions.append(rf"\orderExampleRow{{{i}}}{{{day}}}{{{color}}}{{{role_labels[role_by_color[color]]}}}%")
    definitions.append("}")
    return readable, definitions


def cache_figure(cache):
    late = [r for r in cache if r["question"] in ("post_c", "post_d") and clean_eligible(r)]
    key_fields = ("model", "context", "source", "target", "question")
    index = defaultdict(dict)
    for r in late:
        index[tuple(r[k] for k in key_fields)][r["arm"]] = r
    source_errors = []
    for key, arms in index.items():
        original = arms["imported_context"]
        if not designated_hit(original):
            record = dict(zip(key_fields, key, strict=True))
            record.update(target_color=original["target_answer"], source_color=original["source_answer"])
            for arm in ("imported_context", "target_early_imported_late", "source_early_target_late",
                        "target_early_source_late", "target_early_within_late"):
                record[arm + "_color"] = arms[arm]["winner"].strip()
                record[arm + "_target_gap"] = arms[arm]["target_minus_strongest_other_logit"]
            source_errors.append(record)
    lines = [r"\newcommand{\cacheCounts}{%"]
    pairs = (("From source", ("no_edit", "source_early_target_late")),
             ("From target", ("target_early_source_late", "clean_target")))
    for label, names in pairs:
        cells = [f"{sum(designated_hit(arms[n]) for arms in index.values())}/{len(index)}" for n in names]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines.append("}")
    start, stop = "imported_context_target_gap", "target_early_imported_late_target_gap"
    values = [float(row[field]) for row in source_errors for field in (start, stop)]
    low, high = min(-1, floor(min(values))), max(1, ceil(max(values)))
    step = max(1, ceil((high - low) / 6))
    low, high = floor(low / step) * step, ceil(high / step) * step
    lines.extend([macro("cacheLow", low), macro("cacheHigh", high),
                  macro("cacheTicks", ",".join(str(v) for v in range(low, high + 1, step))),
                  r"\newcommand{\cacheGapRows}{%"])
    for i, row in enumerate(source_errors):
        model = "Qwen" if row["model"].startswith("Qwen/") else "SmolLM2"
        label = f"{row['source']}" + r"$\to$" + row["target"]
        a, b = float(row[start]), float(row[stop])
        lines.append(rf"\cacheGapRow{{{i}}}{{{model}, {row['context']}}}{{{label}}}{{{a:.5f}}}{{{b:.5f}}}%")
    lines.append("}")
    return source_errors, lines


def cache_readouts(cache):
    """Compare the same continuation before and after switching the early cue entries."""
    key_fields = ("model", "context", "source", "target", "question")
    by_readout = defaultdict(dict)
    for row in cache:
        key = tuple(row[k] for k in key_fields)
        by_readout[key][row["arm"]] = row

    records = []
    for key, arms in sorted(by_readout.items()):
        before = arms["imported_context"]
        after = arms["target_early_imported_late"]
        target = arms["clean_target"]
        margin = "target_minus_strongest_other_logit"
        record = dict(zip(key_fields, key, strict=True))
        record.update(
            clean_eligible=clean_eligible(before), target_answer=target["target_answer"],
            natural_target_token=target["winner"].strip(), imported_token=before["winner"].strip(),
            repaired_token=after["winner"].strip(), natural_target_margin=target[margin],
            imported_margin=before[margin], repaired_margin=after[margin],
            change_in_margin=float(after[margin]) - float(before[margin]),
            matches_natural_before=before["winner_id"] == target["winner_id"],
            matches_natural_after=after["winner_id"] == target["winner_id"],
            both_source_correct=designated_hit(arms["no_edit"]),
            target_early_only_correct=designated_hit(arms["target_early_source_late"]),
            target_late_only_correct=designated_hit(arms["source_early_target_late"]),
            both_target_correct=designated_hit(target),
        )
        records.append(record)
    return records


def outcome_table(cache):
    arms = ("imported_context", "target_early_imported_late")
    late = [row for row in cache if row["question"] in ("post_c", "post_d") and row["arm"] in arms]
    eligible = [row for row in late if clean_eligible(row)]
    lines = [r"\newcommand{\weekdayOutcomeRows}{%"]
    for label, rows, score in (("Task accuracy, eligible lookups", eligible, designated_hit),
                               ("Task accuracy, all lookups", late, designated_hit),
                               ("Top-token agreement with unedited target, all lookups", late, natural_agreement)):
        cells = [label]
        for arm in arms:
            selected = [row for row in rows if row["arm"] == arm]
            cells.append(f"{sum(map(score, selected))}/{len(selected)}")
        lines.append(" & ".join(cells) + r" \\")
    return [*lines, "}"]


def margin_table(readouts):
    eligible = defaultdict(dict)
    for row in readouts:
        if row["clean_eligible"]:
            key = row["model"], row["context"], row["source"], row["target"]
            eligible[row["question"]][key] = row["change_in_margin"]
    matched = set.intersection(*(set(values) for values in eligible.values()))
    lines = [macro("matchedReadoutCount", len(matched)), r"\newcommand{\weekdayMarginRows}{%"]
    for question, label in (("report", "Weekday name"), ("pre_code", "First-chart color"),
                            ("post_c", "Second-chart color (C)"), ("post_d", "Second-chart color (D)")):
        values = eligible[question]
        mean_all = fmean(values.values())
        mean_matched = fmean(values[k] for k in matched)
        lines.append(rf"{label} & {len(values)} & {mean_all:+.3f} & {mean_matched:+.3f}"
                     rf" & \matchedMarginPoint{{{mean_matched:.6f}}} \\")
    return [*lines, "}"]


def evidence(conflicts, fixed, orders, cache):
    diagnostic, order_tex = reordered_figure(orders)
    failures, cache_tex = cache_figure(cache)
    readouts = cache_readouts(cache)
    tables = {"month-conflict-groups.csv": month_groups(conflicts), "weekday-row-predictions.csv": diagnostic,
              "weekday-source-errors.csv": failures, "weekday-cache-readouts.csv": readouts}
    figures = [*first_example(fixed), *order_tex, *cache_tex, *outcome_table(cache), *margin_table(readouts)]
    return tables, "\n".join([*figures, ""])
