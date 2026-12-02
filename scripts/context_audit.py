"""Audit donor-format outcomes, paired margins and displacement geometry from v0.1.6."""

import argparse
from math import isclose, sqrt
from statistics import mean, median

from month_swap.sources import require
from prefix_matching import IMPORTED, MATCHED, archive_rows as matching_archive
from prefix_transfer import (
    QUESTIONS, ROOT, archive_rows as transfer_archive, clean_eligible, designated_hit, other, render, row_key,
)


TRANSFER = "cross_format_delta"
FIELDS = (
    "analysis", "subset", "question", "measure", "a", "b", "n",
    "a_count", "b_count", "both_count", "neither_count", "reference_ids_differ", "strongest_other_ids_differ",
    "a_min", "a_mean", "a_median", "a_max", "b_min", "b_mean", "b_median", "b_max",
    "mean_a_minus_b", "median_a_minus_b", "mean_absolute_difference", "a_higher", "b_higher", "equal",
)
COMPARISONS = {
    "matched_name": (IMPORTED, MATCHED),
    "lens_length": ("pca_at_lens_length", "lens_at_lens_length"),
    "pca_length": ("pca_at_pca_length", "lens_at_pca_length"),
}
MARGINS = ("target_minus_source_logit", "target_minus_strongest_other_logit")


def index_archive(rows):
    index = {row_key(row): row for row in rows}
    require(len(index) == len(rows), "Duplicate archived readouts")
    return index


def metric_row(analysis, subset, question, measure, a, b, n, **metrics):
    row = dict.fromkeys(FIELDS, "")
    row.update(analysis=analysis, subset=subset, question=question, measure=measure, a=a, b=b, n=n)
    row.update({key: round(value, 8) if isinstance(value, float) else value for key, value in metrics.items()})
    return row


def counts(hits):
    return {"a_count": sum(a for a, _ in hits), "b_count": sum(b for _, b in hits),
            "both_count": sum(a and b for a, b in hits), "neither_count": sum(not (a or b) for a, b in hits)}


def moments(values, label):
    values = list(values)
    return {f"{label}_min": min(values), f"{label}_mean": mean(values),
            f"{label}_median": median(values), f"{label}_max": max(values)}


def paired_values(a, b):
    differences = [left - right for left, right in zip(a, b, strict=True)]
    return {**moments(a, "a"), **moments(b, "b"), "mean_a_minus_b": mean(differences),
            "median_a_minus_b": median(differences), "mean_absolute_difference": mean(map(abs, differences)),
            "a_higher": sum(x > 0 for x in differences), "b_higher": sum(x < 0 for x in differences),
            "equal": sum(x == 0 for x in differences)}


def context_rows(imports, matched):
    eligible = [r for r in imports if clean_eligible(r)]
    cohorts = {
        "all": imports, "eligible": eligible, "eligible_errors": [r for r in eligible if not designated_hit(r)],
        "natural_targets_differ": [r for r in imports if r["target_clean_id"] != r["other_target_clean_id"]],
        "eligible_natural_targets_differ": [r for r in eligible if r["target_clean_id"] != r["other_target_clean_id"]],
    }
    for subset, rows in cohorts.items():
        for question in ("all", *QUESTIONS):
            panel = [r for r in rows if question == "all" or r["question"] == question]
            for role in ("target", "source"):
                recipient, donor = f"{role}_clean_id", f"other_{role}_clean_id"
                pairs = [(r["winner_id"] == r[recipient], r["winner_id"] == r[donor]) for r in panel]
                yield metric_row("context", subset, question, "imported_winner_agreement",
                                 f"recipient_clean_{role}", f"donor_clean_{role}", len(panel), **counts(pairs),
                                 reference_ids_differ=sum(r[recipient] != r[donor] for r in panel))
            pairs = []
            for r in panel:
                native = matched[*row_key(r)[:4], MATCHED, r["question"]]
                if native["winner_id"]:
                    competitor = native["strongest_other_id"]
                    pairs.append((r["winner_id"] == competitor, r["other_target_clean_id"] == competitor))
            yield metric_row("context", subset, question, "matches_matched_native_strongest_other",
                             "imported_winner", "donor_clean_target", len(pairs), **counts(pairs))


def matched_rows(imports, matched):
    eligible = [r for r in imports if clean_eligible(r)]
    reference_fields = ("revision", "source_answer_id", "target_answer_id", "source_clean_id", "target_clean_id")
    for subset, (left, right) in COMPARISONS.items():
        eligible_pairs = []
        for transfer in eligible:
            prefix = row_key(transfer)[:4]
            q = transfer["question"]
            first, second = matched[*prefix, left, q], matched[*prefix, right, q]
            require(all(first[k] == second[k] == transfer[k] for k in reference_fields),
                    f"Inconsistent clean references at {prefix}, {q}")
            if first["winner_id"] and second["winner_id"]:
                eligible_pairs.append((first, second))
        for question in ("all", *QUESTIONS):
            pairs = [(a, b) for a, b in eligible_pairs if question in ("all", a["question"])]
            yield metric_row("paired", subset, question, "designated_target_wins", left, right, len(pairs),
                             **counts([(designated_hit(a), designated_hit(b)) for a, b in pairs]),
                             strongest_other_ids_differ=sum(a["strongest_other_id"] != b["strongest_other_id"]
                                                            for a, b in pairs))
            for margin in MARGINS:
                values = paired_values([float(a[margin]) for a, _ in pairs], [float(b[margin]) for _, b in pairs])
                yield metric_row("paired", subset, question, margin, left, right, len(pairs), **values)


def relative_distance(length_ratio, cosine):
    """Distance from the edited to the natural target residual, in native donor lengths."""
    return sqrt(1 + length_ratio ** 2 - 2 * length_ratio * cosine)


def imported_geometry(row):
    ratio = float(row["other_donor_norm"]) / float(row["within_donor_norm"])
    cosine = float(row["donor_delta_cosine"])
    return ratio, cosine, relative_distance(ratio, cosine)


def geometry_rows(imports, transfer, matched):
    prefixes = [row for row in imports if row["question"] == "report"]
    geometry_fields = ("length_over_donor", "cosine_with_natural_donor", "distance_to_natural_target_over_donor")
    for j, field in enumerate(geometry_fields):
        yield metric_row("geometry", "all", "", field, IMPORTED, "", len(prefixes),
                         **moments((imported_geometry(r)[j] for r in prefixes), "a"))

    successor = [r for r in imports if r["question"] == "successor" and clean_eligible(r)]
    for subset, panel in (("eligible_successor", successor),
                          ("eligible_october_successor", [r for r in successor if r["target"] == "October"])):
        hits = [imported_geometry(r)[2] for r in panel if designated_hit(r)]
        misses = [imported_geometry(r)[2] for r in panel if not designated_hit(r)]
        yield metric_row("geometry", subset, "successor", geometry_fields[2], "target_win", "target_miss", len(panel),
                         a_count=len(hits), b_count=len(misses), **moments(hits, "a"), **moments(misses, "b"))

    old_arms = {"pca": "cross_format_pca2_projection", "lens": "lens_projection"}
    for length in ("lens", "pca"):
        measures = {arm: [] for arm in old_arms}
        for row in prefixes:
            prefix = row_key(row)[:4]
            norm = float(row["within_donor_norm"])
            native = {arm: matched[*prefix, f"{arm}_at_{length}_length", "report"] for arm in old_arms}
            require(isclose(float(native["pca"]["requested_norm"]), float(native["lens"]["requested_norm"]),
                            abs_tol=2e-5, rel_tol=2e-6), f"Unmatched projection lengths for {prefix}")
            for direction, previous in old_arms.items():
                measurement = native[direction]
                requested = float(measurement["requested_norm"])
                require(isclose(float(measurement["achieved_norm"]), requested, abs_tol=2e-5, rel_tol=2e-6),
                        f"Achieved projection length differs for {prefix}, {direction}")
                # Geometry refers to the requested vector, before the float32 hook cast.
                ratio = requested / norm
                cosine = float(measurement["native_norm"]) / norm
                # Orthogonality gives cos(delta, P delta) = ||P delta|| / ||delta||.
                energy = float(transfer[*prefix, previous, "report"]["projection_energy_fraction"])
                require(isclose(cosine ** 2, energy, abs_tol=2e-5), f"Projection energy differs for {prefix}")
                measures[direction].append((ratio, cosine, relative_distance(ratio, cosine)))
        for j, field in enumerate(geometry_fields):
            yield metric_row("geometry", f"{length}_length", "", field, "pca", "lens", len(prefixes),
                             **paired_values([p[j] for p in measures["pca"]], [p[j] for p in measures["lens"]]))


def audit_rows(transfer_rows, matching_rows):
    transfer, matched = index_archive(transfer_rows), index_archive(matching_rows)
    imports = [r for r in transfer_rows if r["arm"] == TRANSFER]
    require(len(imports) == 48 * len(QUESTIONS), "Incomplete imported readout panel")
    for row in imports:
        model, context, source, target, _, q = row_key(row)
        for role, pair in (("source", (source, target)), ("target", (target, source))):
            recipient = transfer[model, context, *pair, "source", q]
            donor = transfer[model, other(context), *pair, "source", q]
            require(row[f"{role}_clean_id"] == recipient["winner_id"]
                    and row[f"other_{role}_clean_id"] == donor["winner_id"],
                    f"Inconsistent natural winners for {model}, {context}, {source}, {target}, {q}")
        verified = matched[model, context, source, target, IMPORTED, q]
        require(row["winner_id"] == verified["winner_id"], f"Imported outcome changed for {row_key(row)}")
    yield from context_rows(imports, matched)
    yield from matched_rows(imports, matched)
    yield from geometry_rows(imports, transfer, matched)


def report(rows, archive, match_archive):
    for row in rows:
        if row["analysis"] == "context" and row["measure"] == "imported_winner_agreement" and row["a"] == "recipient_clean_target":
            if row["question"] == "all" or row["subset"] in ("eligible_errors", "natural_targets_differ"):
                print(f"{row['subset']} / {row['question']} (n={row['n']}): imported winner agrees with "
                      f"recipient {row['a_count']}, donor {row['b_count']}, both {row['both_count']}, "
                      f"neither {row['neither_count']}; clean target identities differ in {row['reference_ids_differ']}")
        if row["analysis"] == "paired" and row["measure"] in MARGINS:
            print(f"{row['subset']} / {row['question']} / {row['measure']} (n={row['n']}): "
                  f"mean change {row['mean_a_minus_b']:+.3f}, median {row['median_a_minus_b']:+.3f}; "
                  f"A higher {row['a_higher']}, B higher {row['b_higher']}, tied {row['equal']}")
        if row["analysis"] == "geometry" and row["measure"] == "distance_to_natural_target_over_donor":
            print(f"{row['subset']} / {row['a']} / {row['b']} (n={row['n']}): median relative distance "
                  f"{row['a_median']:.3f}" + (f" vs {row['b_median']:.3f}" if row["b"] else ""))

    print("Naming-matched successor disagreements and both-miss cases")
    transfer, matched = index_archive(archive), index_archive(match_archive)
    for row in archive:
        if row["arm"] != TRANSFER or row["question"] != "successor" or not clean_eligible(row):
            continue
        prefix = row_key(row)[:4]
        native = matched[*prefix, MATCHED, "successor"]
        if native["winner_id"] and not (designated_hit(row) and designated_hit(native)):
            model, context, source, target = prefix
            donor = transfer[model, other(context), target, source, "source", "successor"]
            recipient = transfer[model, context, target, source, "source", "successor"]
            print(f"  {model} / {context} / {source} to {target}: imported {row['winner'].strip()}, "
                  f"matched native {native['winner'].strip()}, clean donor {donor['winner'].strip()}, "
                  f"clean recipient {recipient['winner'].strip()}")


def detailed_report(archive, match_archive):
    matched = index_archive(match_archive)
    vocabulary = {(r["model"], r["winner_id"]): r["winner"].strip() for r in (*archive, *match_archive) if r["winner_id"]}
    print("Readouts where the clean targets disagree or an eligible imported output misses")
    for question in QUESTIONS:
        for row in archive:
            if row["arm"] != TRANSFER or row["question"] != question:
                continue
            targets_differ = row["target_clean_id"] != row["other_target_clean_id"]
            if not targets_differ and (not clean_eligible(row) or designated_hit(row)):
                continue
            model, context, source, target = row_key(row)[:4]
            native = matched[model, context, source, target, MATCHED, question]
            competitor = native["strongest_other_id"]
            labels = [vocabulary[model, row[k]] for k in ("source_clean_id", "other_source_clean_id", "target_clean_id",
                                                         "other_target_clean_id", "winner_id")]
            source_recipient, source_donor, target_recipient, target_donor, winner = labels
            alternative = vocabulary.get((model, competitor), competitor) if competitor else "unmeasured"
            print(f"  {question} / {model} / {context} / {source} to {target} (eligible {clean_eligible(row)}). "
                  f"Clean source {source_recipient} / {source_donor}, clean target {target_recipient} / {target_donor} "
                  f"(recipient / donor), imported {winner}, matched native strongest other {alternative}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated CSV with the saved copy.")
    parser.add_argument("--details", action="store_true", help="Print individual format disagreements and eligible errors.")
    args = parser.parse_args()
    transfer, matched = transfer_archive(), matching_archive()
    rows = list(audit_rows(transfer, matched))
    path = ROOT / "results" / "context-audit.csv"
    contents = render(rows)
    if args.check:
        if not path.is_file() or path.read_bytes() != contents:
            parser.exit(1, f"Stale context audit table: {path.name}\n")
    else:
        path.write_bytes(contents)
    report(rows, transfer, matched)
    if args.details:
        detailed_report(transfer, matched)


if __name__ == "__main__":
    main()
