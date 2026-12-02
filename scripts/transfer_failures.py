"""Join the four archived outcomes of each cross-format prefix intervention."""

import argparse
from itertools import permutations, product
from statistics import mean

from month_swap.sources import require
from prefix_transfer import (
    MODELS, MONTHS, QUESTIONS, ROOT, STEMS, archive_rows, clean_eligible, other, render, row_key,
)
from shared_prefix import TARGETS


ARM = "cross_format_delta"
FIELD_NAMES = {"report": "name", "number": "number", "holiday": "holiday", "successor": "successor"}
# Prompt answer labels can be present even when their token never won in the archive.
TARGET_LABELS = {month: dict(zip(QUESTIONS, (month, *TARGETS[month]), strict=True)) for month in MONTHS}
MARGIN = "target_minus_source_logit"


def transfer_rows(archive):
    indexed = {row_key(row): row for row in archive}
    require(len(indexed) == len(archive), "Duplicate prefix-transfer conditions")
    cases = [(model, revision, context, source, target) for model, revision, _ in MODELS.values()
             for context, (source, target) in product(STEMS, permutations(MONTHS, 2))]
    expected = {(model, context, source, target, ARM, q) for model, _, context, source, target in cases
                for q in QUESTIONS}
    require({key for key in indexed if key[4] == ARM} == expected, "Unexpected cross-format coverage")

    for model, revision, context, source, target in cases:
        key = (model, context, source, target)
        row = {"model": model, "revision": revision, "recipient_format": context, "donor_format": other(context),
               "source": source, "target": target}
        for q, label in FIELD_NAMES.items():
            imported = indexed[*key, ARM, q]
            source_clean = indexed[*key, "source", q]
            target_clean = indexed[model, context, target, source, "source", q]
            native = indexed[*key, "within_donor", q]
            require(all(record["revision"] == revision for record in (imported, source_clean, target_clean, native))
                    and imported["delta_context"] == row["donor_format"], f"Wrong provenance for {key}, {q}")
            require(imported["source_answer_id"] == source_clean["source_answer_id"] == native["source_answer_id"]
                    and imported["target_answer_id"] == target_clean["source_answer_id"] == native["target_answer_id"]
                    and imported["source_clean_id"] == source_clean["winner_id"]
                    and imported["target_clean_id"] == target_clean["winner_id"],
                    f"Mismatched answer identities or clean winners for {key}, {q}")
            eligible = clean_eligible(imported)
            margin = float(imported[MARGIN])
            # The archive stores target minus winner. The reader table reports a nonnegative deficit.
            deficit = float(imported["target_minus_winner_logit"])
            require(deficit <= 0, f"Target cannot outscore the winner for {key}, {q}")
            source_margin = float(source_clean[MARGIN])
            native_gain = float(native[MARGIN]) - source_margin
            require(not eligible or native_gain > 0, f"Expected positive within-format donor gain for {key}, {q}")
            values = {
                "designated_target": TARGET_LABELS[target][q], "designated_target_id": int(imported["target_answer_id"]),
                "designated_source_id": int(imported["source_answer_id"]),
                "winner": imported["winner"], "winner_id": int(imported["winner_id"]),
                "clean_source_winner": source_clean["winner"], "clean_source_winner_id": int(source_clean["winner_id"]),
                "clean_target_winner": target_clean["winner"], "clean_target_winner_id": int(target_clean["winner_id"]),
                "clean_eligible": eligible, "target_rank": int(imported["target_rank"]),
                "target_deficit": abs(deficit), "target_minus_source": margin,
                "margin_recovery": round((margin - source_margin) / native_gain, 8) if eligible else "",
            }
            row.update({f"{label}_{field}": value for field, value in values.items()})
        yield row


def report(rows):
    fields = tuple(FIELD_NAMES.values())
    all_four = [r for r in rows if all(r[f"{field}_clean_eligible"] for field in fields)]
    for field in fields:
        eligible = [r for r in rows if r[f"{field}_clean_eligible"]]
        ranks = [r[f"{field}_target_rank"] for r in eligible]
        higher = sum(r[f"{field}_target_minus_source"] > 0 for r in eligible)
        recovery = mean(r[f"{field}_margin_recovery"] for r in eligible)
        matched = mean(r[f"{field}_margin_recovery"] for r in all_four)
        print(f"{field}: {ranks.count(1)} rank one and {ranks.count(2)} rank two out of {len(eligible)}; "
              f"{higher} beat source; mean margin recovery {recovery:.2%} "
              f"({matched:.2%} on {len(all_four)} all-four-eligible configurations)")

    name_margins = [r["name_target_minus_source"] for r in rows]
    print(f"The designated target name leads the designated source name by {min(name_margins):.3f} to "
          f"{max(name_margins):.3f} logits. Naming runner-up logits are absent from the archive.")
    print("Clean-eligible successor misses after a correct name")
    for r in rows:
        if (r["name_winner_id"] == r["name_designated_target_id"] and r["successor_clean_eligible"]
                and r["successor_winner_id"] != r["successor_designated_target_id"]):
            print(f"  {r['model']} {r['donor_format']} to {r['recipient_format']}, {r['source']} to {r['target']}: "
                  f"{r['successor_winner'].strip()} wins, {r['successor_designated_target']} "
                  f"ranks {r['successor_target_rank']} ({r['successor_target_deficit']:.3f} logits behind)")
    print("Imported October number outputs")
    for context in STEMS:
        october = [r for r in rows if r["target"] == "October" and r["recipient_format"] == context]
        outputs = ", ".join(r["number_winner"].strip() for r in october)
        natural = ", ".join(sorted({r["number_clean_target_winner"].strip() for r in october}))
        print(f"  {other(context)} to {context}: {outputs} (clean targets answer {natural})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated table with the saved copy.")
    args = parser.parse_args()
    rows = list(transfer_rows(archive_rows()))
    path = ROOT / "results" / "transfer-failures.csv"
    contents = render(rows)
    if args.check:
        if not path.is_file() or path.read_bytes() != contents:
            parser.exit(1, f"Stale transfer failure table: {path.name}\n")
    else:
        path.write_bytes(contents)
    report(rows)


if __name__ == "__main__":
    main()
