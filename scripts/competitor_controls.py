"""Test first-token competition from the checksummed month replay, without model inference.

Mask only the leading-space title-case target-month token. Holiday ranks count
strictly higher full-vocabulary logits. Successor ranks use archived top five
and conservative bounds when a token is absent or probabilities round equal.
A rank of one permits ties. Blank upper rank bounds indicate right-censoring.
This output-only test does not regenerate answers.
"""

import argparse
from collections import Counter
from pathlib import Path

from month_swap.replay import PUBLISHED_COMPONENT_GAINS, published_component_sources
from month_swap.report import indexed, load
from reader_tables import render

ROOT = Path(__file__).resolve().parents[1]


def top5_rank(top, token_id, cutoff):
    """Bound strict rank using top-k order and strictly higher rounded probabilities."""
    for position, token in enumerate(top, 1):
        if token["id"] == token_id:
            return 1 + sum(t["probability"] > token["probability"] for t in top), position
    return 1 + sum(t["probability"] > cutoff for t in top), ""


def archived_top5(row, answer_id, source_id, month_id):
    top = row["first_token_top5"]
    masked = [token for token in top if token["id"] != month_id]
    # Unseen tokens may tie the original fifth token, even if it is masked.
    cutoff = top[-1]["probability"]
    before_lo, before_hi = top5_rank(top, answer_id, cutoff)
    after_lo, after_hi = top5_rank(masked, answer_id, cutoff)
    source_lo, source_hi = top5_rank(masked, source_id, cutoff)
    month_lo, month_hi = top5_rank(top, month_id, cutoff)
    tied_lead = masked[0]["probability"] == masked[1]["probability"]
    masked_winner = None if tied_lead else masked[0]
    return {
        "greedy_first_token": top[0]["text"],
        "greedy_is_target_month": top[0]["id"] == month_id,
        "target_month_rank_lo": month_lo, "target_month_rank_hi": month_hi,
        "target_rank_lo": before_lo, "target_rank_hi": before_hi,
        "masked_target_rank_lo": after_lo, "masked_target_rank_hi": after_hi,
        "masked_rank_one": True if after_hi == 1 else False if after_lo > 1 else "",
        "masked_winner": masked_winner["text"] if masked_winner else "",
        "masked_winner_is_source_answer": masked_winner["id"] == source_id if masked_winner else "",
        "masked_source_rank_lo": source_lo, "masked_source_rank_hi": source_hi,
    }


def archived_full_ranks(row, month):
    rank = row["target_answer_rank"]
    month_rank = row["target_month_rank"]
    margin = row["month_minus_answer_logit"]
    # Strict rank order entails strict logit order, even if the margin rounds to zero.
    # Equal strict ranks imply the same logit under the archive's rank definition.
    masked_rank = rank - (month_rank < rank)
    return {
        "greedy_first_token": "",
        "greedy_is_target_month": row["greedy_text"] == " " + month,
        "target_month_rank_lo": month_rank, "target_month_rank_hi": month_rank,
        "target_rank_lo": rank, "target_rank_hi": rank,
        "masked_target_rank_lo": masked_rank, "masked_target_rank_hi": masked_rank,
        "masked_rank_one": masked_rank == 1,
        "masked_winner": "", "masked_winner_is_source_answer": "",
        "masked_source_rank_lo": "", "masked_source_rank_hi": "",
        "month_minus_answer_logit": margin,
    }


def base(study, case, panel, task, arm, row, source_answer, target_answer, **fields):
    month = case["target"]
    return {
        "model": study["model"], "panel": panel, "task": task, "swap": case["id"],
        "arm": arm, "setting": "", "background_mask": "", "fitted_loss": "",
        "source_answer": source_answer, "target_answer": target_answer,
        "masked_token": " " + month, "masked_token_id": study["concept_token_ids"][month],
        "greedy_output": row["greedy_text"], "greedy_target_hit": row["target_hit"],
        "greedy_source_hit": row["source_hit"], "month_minus_answer_logit": "", **fields,
    }


def holiday_rows(study):
    clean = published_component_sources(study)[0]["clean_baselines"]
    for case in study["published_month_angle_sweep"]["cases"]:
        source = clean[case["source"]]["holiday"]
        target = clean[case["target"]]["holiday"]
        source_answer, target_answer = (item["expected_answer"] for item in (source, target))
        month_id = study["concept_token_ids"][case["target"]]
        source_id, target_id = (literal_first_id(item) for item in (source, target))
        for arm, row in (("clean_source", source), ("clean_target", target)):
            result = base(study, case, "angle_sweep", "holiday", arm, row, source_answer, target_answer,
                          greedy_target_hit=target_answer == row["expected_answer"] and row["target_hit"],
                          greedy_source_hit=source_answer == row["expected_answer"] and row["source_hit"])
            yield {**result, **archived_top5(row, target_id, source_id, month_id)}
        for ctx in case["contexts"]:
            panel = indexed(ctx)
            omitted = panel["omitted", 0]
            for arm, gain, point in [("omitted", 0, omitted)] + [
                ("fitted", gain, panel[0, gain]) for gain in PUBLISHED_COMPONENT_GAINS
            ]:
                row = point["holiday"]
                fitted_loss = (arm == "fitted" and omitted["number"]["target_hit"]
                               and omitted["holiday"]["target_hit"] and point["number"]["target_hit"]
                               and not row["target_hit"])
                result = base(study, case, "angle_sweep", "holiday", arm, row, source_answer, target_answer,
                              setting=gain, background_mask=ctx["background_mask"], fitted_loss=fitted_loss)
                yield {**result, **archived_full_ranks(row, case["target"])}


def literal_first_id(row):
    if not row["target_literal_first_token_hit"]:
        raise ValueError(f"Expected clean literal first token for {row['expected_answer']}")
    return row["first_token_top5"][0]["id"]


def successor_rows(study):
    late = study["four_attributes"]
    for panel, archive in (("final_token_late_dose", late), ("whole_query_uniform", late["whole_query_control"])):
        clean = archive["clean_baselines"]
        for case in archive["cases"]:
            source = clean[case["source"]]["next_month"]
            target = clean[case["target"]]["next_month"]
            spec = case["specs"]["next_month"]
            source_answer, target_answer = spec["source_answer"], spec["target_answer"]
            source_id, target_id = (literal_first_id(item) for item in (source, target))
            month_id = study["concept_token_ids"][case["target"]]
            if len({source_id, target_id, month_id}) != 3:
                raise ValueError(f"Overlapping answer and mask for {case['id']}")
            for arm, row, dose in [
                ("clean_source", source, ""), ("clean_target", target, ""),
                *((("edited" if point["alpha"] or archive is late else "zero_unedited"),
                   point["next_month"], point["alpha"]) for point in case["doses"]),
            ]:
                clean_hits = ({"greedy_target_hit": arm == "clean_target",
                               "greedy_source_hit": arm == "clean_source"} if arm.startswith("clean_") else {})
                result = base(study, case, panel, "next_month", arm, row, source_answer, target_answer,
                              setting=dose, **clean_hits)
                yield {**result, **archived_top5(row, target_id, source_id, month_id)}


def control_rows(studies):
    for study in studies:
        yield from holiday_rows(study)
        if "four_attributes" in study:
            yield from successor_rows(study)


def report(rows):
    fitted = [r for r in rows if r["arm"] == "fitted"]
    losses = [r for r in fitted if r["fitted_loss"]]
    print(f"Holiday, {len(losses)}/{len(fitted)} fitted settings lose only the holiday from both.")
    print(f"After masking, {sum(r['masked_rank_one'] is True for r in losses)}/{len(losses)} "
          "lost holiday tokens have no strictly higher vocabulary token.")
    echoes = [r for r in fitted if r["greedy_is_target_month"]]
    print(f"All fitted holiday settings: {sum(r['greedy_target_hit'] for r in fitted)}/{len(fitted)} "
          f"correct before exclusion; among {len(echoes)} month-name wins, "
          f"{sum(r['masked_rank_one'] is True for r in echoes)} target holidays remain at rank one.")
    for panel in ("final_token_late_dose", "whole_query_uniform"):
        panel_rows = [r for r in rows if r["panel"] == panel]
        for label, subset in (
            ("clean source", [r for r in panel_rows if r["arm"] == "clean_source"]),
            ("clean target", [r for r in panel_rows if r["arm"] == "clean_target"]),
            ("zero-dose", [r for r in panel_rows if r["setting"] == 0]),
            ("nonzero-dose", [r for r in panel_rows if r["setting"] != "" and r["setting"] > 0]),
            ("dose 2", [r for r in panel_rows if r["setting"] == 2]),
        ):
            echoes = [r for r in subset if r["greedy_is_target_month"]]
            winners = Counter("target" if r["masked_rank_one"] is True else
                              "source" if r["masked_winner_is_source_answer"] is True else
                              "other" if r["masked_winner"] else "unresolved" for r in echoes)
            print(f"{panel}, {label} ({len(subset)}): greedy target={sum(r['greedy_target_hit'] for r in subset)}, "
                  f"greedy source={sum(r['greedy_source_hit'] for r in subset)}, "
                  f"echoes={len(echoes)}, masked target rank 1={sum(r['masked_rank_one'] is True for r in subset)}, "
                  f"among echoes after masking {dict(winners)}, "
                  f"target outside top five={sum(r['target_rank_hi'] == '' for r in subset)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    _, studies = load(ROOT / "data")
    rows = list(control_rows(studies))
    path = ROOT / "results" / "competitor-controls.csv"
    content = render(rows)
    if args.check:
        if not path.is_file() or path.read_bytes() != content:
            parser.exit(1, f"Stale control table: {path.name}\n")
    else:
        path.write_bytes(content)
    report(rows)


if __name__ == "__main__":
    main()
