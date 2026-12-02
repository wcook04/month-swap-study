"""Recover clean target margins and compare the shared-prefix donor components."""

import argparse
from itertools import permutations, product
from math import isfinite, sqrt
from statistics import mean, median

from month_swap.sources import MODELS, require
from reader_tables import render
from shared_prefix import MONTHS, QUESTIONS, ROOT, read_archive


ARMS = {
    "source": "source",
    "plane": "donor_plane",
    "remainder": "donor_complement",
    "full_donor": "donor",
    "plane_at_donor_norm": "plane_at_donor_norm",
    "remainder_at_plane_norm": "complement_at_plane_norm",
}
CASE = ("model", "revision", "source", "target", "question")
ANSWERS = ("source_answer_id", "target_answer_id")
MARGIN = "target_minus_source_logit"


def margin_rows(archive):
    selected = [row for row in archive if row["arm"] in ARMS.values()]
    indexed = {tuple(r[field] for field in (*CASE, "arm")): r for r in selected}
    cases = [(model, revision, source, target, question) for model, revision, _ in MODELS.values()
             for (source, target), question in product(permutations(MONTHS, 2), QUESTIONS)]
    expected = {(*case, arm) for case, arm in product(cases, ARMS.values())}
    require(len(indexed) == len(selected) and indexed.keys() == expected,
            "Missing, unexpected or duplicated prefix conditions")

    for case in cases:
        model, revision, source, target, question = case
        panel = {label: indexed[(*case, arm)] for label, arm in ARMS.items()}
        clean_source = panel["source"]
        # The reversed source row uses the clean target prefix but measures the opposite margin.
        # Its archived rank is also for the opposite answer.
        clean_target = indexed[model, revision, target, source, question, "source"]
        source_id, target_id = (clean_source[field] for field in ANSWERS)
        require((clean_target["target_answer_id"], clean_target["source_answer_id"]) == (source_id, target_id),
                f"Reversed source row must reverse the answer IDs for {case}")
        donor_norm = float(clean_source["donor_norm"])
        plane_norm = float(clean_source["donor_plane_norm"])
        require(isfinite(donor_norm) and 0 < plane_norm < donor_norm, f"Invalid edit lengths for {case}")
        plane_fraction = plane_norm / donor_norm
        row = dict(zip(CASE, case, strict=True))
        row.update(first_block=int(clean_source["first_block"]), source_answer_id=int(source_id),
                   target_answer_id=int(target_id),
                   clean_eligible=clean_source["winner_id"] == source_id and clean_target["winner_id"] == target_id,
                   clean_target_winner_id=int(clean_target["winner_id"]),
                   donor_norm=donor_norm, plane_norm=plane_norm,
                   plane_length_fraction=round(plane_fraction, 9),
                   remainder_length_fraction=round(sqrt(1 - plane_fraction ** 2), 9),
                   clean_target_margin=-float(clean_target[MARGIN]))
        for label, measurement in panel.items():
            require((measurement["source_answer_id"], measurement["target_answer_id"]) == (source_id, target_id),
                    f"Inconsistent answer IDs for {case}, {label}")
            row[f"{label}_margin"] = float(measurement[MARGIN])
            row[f"{label}_winner_id"] = int(measurement["winner_id"])
            row[f"{label}_target_rank"] = int(measurement["target_rank"])
        row["additive_margin"] = round(row["plane_margin"] + row["remainder_margin"] - row["source_margin"], 6)
        yield row


def margin_errors(rows, prediction, reference):
    """Return signed prediction minus reference, MAE, RMSE and maximum absolute error."""
    errors = [r[f"{prediction}_margin"] - r[f"{reference}_margin"] for r in rows]
    return mean(errors), mean(map(abs, errors)), sqrt(mean(e ** 2 for e in errors)), max(map(abs, errors))


def intervention_summary(rows, label):
    gains = [r[f"{label}_margin"] - r["source_margin"] for r in rows]
    donor_gains = [r["full_donor_margin"] - r["source_margin"] for r in rows]
    recovery = mean(g / donor for g, donor in zip(gains, donor_gains, strict=True))
    wins = sum(r[f"{label}_winner_id"] == r["target_answer_id"] for r in rows)
    agreements = sum(r[f"{label}_winner_id"] == r["clean_target_winner_id"] for r in rows)
    source_retained = sum(r[f"{label}_winner_id"] == r["source_winner_id"] for r in rows)
    ranks = [r[f"{label}_target_rank"] for r in rows]
    rmse = margin_errors(rows, label, "clean_target")[2]
    print(f"  {label}: mean gain {mean(gains):+.3f}, {sum(g > 0 for g in gains)}/{len(rows)} improved, "
          f"mean recovery {recovery:.2%}, target rank median {median(ranks):g} (range {min(ranks)}–{max(ranks)}), "
          f"designated target wins {wins}, clean target winner matches {agreements}, "
          f"source winner retained {source_retained}, clean target margin RMSE {rmse:.3f}")


def report(rows):
    for label, panel in (("All", rows), ("Clean-eligible", [r for r in rows if r["clean_eligible"]])):
        print(f"{label} readouts (n={len(panel)})")
        for arm in ARMS:
            intervention_summary(panel, arm)
        for reference in ("full_donor", "clean_target"):
            print(f"  Margin prediction errors against {reference} (signed mean, MAE, RMSE, max absolute error)")
            errors = {arm: margin_errors(panel, arm, reference) for arm in ("remainder", "additive")}
            for arm, metrics in errors.items():
                print(f"    {arm}: " + ", ".join(f"{metric:.6f}" for metric in metrics))
            sse_reduction = 1 - (errors["additive"][2] / errors["remainder"][2]) ** 2
            print(f"    Additive prediction reduces squared error by {sse_reduction:.2%}.")
    for arm in ("plane", "remainder"):
        fractions = [r[f"{arm}_length_fraction"] for r in rows]
        print(f"{arm.capitalize()} share of donor length: {min(fractions):.2%}–{max(fractions):.2%} "
              f"(median {median(fractions):.2%}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated CSV with the saved copy.")
    args = parser.parse_args()
    rows = list(margin_rows(read_archive(ROOT)))
    path = ROOT / "results" / "prefix-margins.csv"
    contents = render(rows)
    if args.check:
        if not path.is_file() or path.read_bytes() != contents:
            parser.exit(1, f"Stale prefix margin table: {path.name}\n")
    else:
        path.write_bytes(contents)
    report(rows)


if __name__ == "__main__":
    main()
