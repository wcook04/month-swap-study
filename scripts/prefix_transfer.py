"""Test naming and functional use after editing a shared full-name or abbreviated month cue."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import csv
from itertools import permutations
import json
from math import ceil, isclose
from pathlib import Path

from month_swap.replay import CALIBRATION, capture_blocks, fit_directions
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from reader_tables import render
from shared_prefix import DEMOS, MONTHS, QUESTIONS as FUNCTIONS, ROOT, read_targets


STEMS = {"full_name": "The month of ", "abbreviation": "The month abbreviated as "}
QUESTIONS = {"report": " is named", **FUNCTIONS}
ARMS = (
    "source", "within_donor", "lens_projection", "lens_complement", "lens_projection_at_donor_norm",
    "cross_format_delta", "cross_format_pca2_projection", "random2_projection_seed0",
)
COMPARISONS = ("model", "context", "source", "target", "arm", "question")
MEASURES = (
    "within_donor_norm", "lens_projection_norm", "lens_complement_norm", "other_donor_norm",
    "donor_delta_cosine", "applied_norm", "projection_energy_fraction", "lens_coordinate_max_abs_error",
    "target_minus_source_logit", "target_minus_winner_logit",
)
ARCHIVE = ROOT / "data/prefix-transfer.csv"
SUMMARY = ROOT / "results/prefix-transfer.csv"


def other(context):
    return next(candidate for candidate in STEMS if candidate != context)


def cue(context, month):
    return month if context == "full_name" else month[:3]


def prefix(context, month):
    stem = STEMS[context]
    demos = [f"{stem}{cue(context, m)}{suffix} {answer}." for m, *answers in DEMOS
             for suffix, answer in zip(QUESTIONS.values(), (m, *answers), strict=True)]
    return "\n".join([*demos, f"{stem}{cue(context, month)}"])


def branch_tokens(encode):
    """Require one final cue token within each format and a safe split on every suffix."""
    prefixes, cues = {}, {}
    suffixes = {question: encode(suffix) for question, suffix in QUESTIONS.items()}
    for context in STEMS:
        shared = None
        for month in MONTHS:
            key = context, month
            text = prefix(*key)
            ids = encode(text)
            cue_ids = encode(" " + cue(*key))
            require(len(cue_ids) == 1 and ids[-1:] == cue_ids, f"Expected one final cue token: {key}")
            require(shared is None or ids[:-1] == shared, f"Earlier prefix tokens changed: {key}")
            for question, suffix in QUESTIONS.items():
                require(encode(text + suffix) == ids + suffixes[question],
                        f"A tokenizer merge crossed the branch point: {key}, {question}")
            prefixes[key], cues[key] = ids, cue_ids[0]
            shared = ids[:-1]
    require(all(cues["full_name", month] != cues["abbreviation", month] for month in MONTHS),
            "Each format must use a different cue token")
    return prefixes, cues, suffixes


def arm_displacements(torch, donor, cross, lens_basis, lens_inverse, pca_basis, random_basis):
    plane = lens_basis @ (lens_inverse @ donor)
    complement = donor - plane
    length, plane_length, complement_length = donor.norm(), plane.norm(), complement.norm()
    require(plane_length > 0 and complement_length > 0, "Degenerate donor decomposition")
    require((lens_basis.T @ complement).norm() < 1e-8 * complement_length,
            "Unexpected component of the complement along the lens directions")
    stretched = plane * (length / plane_length)
    require(torch.isclose(stretched.norm(), length), "The stretched projection must match the donor length")
    pca = pca_basis @ (pca_basis.T @ donor)
    random = random_basis @ (random_basis.T @ donor)
    return {
        "source": (None, None),
        "within_donor": (donor, None),
        "lens_projection": (plane, plane),
        "lens_complement": (complement, None),
        "lens_projection_at_donor_norm": (stretched, plane),
        "cross_format_delta": (cross, None),
        "cross_format_pca2_projection": (pca, pca),
        "random2_projection_seed0": (random, random),
    }


def evaluate(short, scratch, evidence, fetch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision, weights = MODELS[short]
    directory = scratch / "models" / short
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        expected = weights if filename == "model.safetensors" else SOURCE_HASHES[f"models/{short}/{filename}"]
        require(file_digest(directory / filename) == expected, f"Unexpected checkpoint file: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").cpu().eval().requires_grad_(False)
    torch.set_num_threads(4)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefixes, cues, suffixes = branch_tokens(encode)
    prefixes = {key: torch.tensor([ids]) for key, ids in prefixes.items()}
    suffixes = {question: torch.tensor([ids]) for question, ids in suffixes.items()}
    site = ceil(.38 * len(model.model.layers)) - 1
    vectors = fit_directions(torch, tokenizer, model, [site], [cues["full_name", m] for m in MONTHS],
                             CALIBRATION.read(evidence, fetch))[0].double()
    expected = read_targets(tokenizer)
    for month in MONTHS:
        expected[month]["report"] = cues["full_name", month]

    def branches(cache):
        return {q: model(input_ids=ids, cache=deepcopy(cache), use_cache=True).logits[0, -1].clone()
                for q, ids in suffixes.items()}

    def edited_branches(ids, delta, lens_inverse, expected_state):
        coordinate_error = ""

        def edit(_, __, output):
            nonlocal coordinate_error
            updated = output.clone()
            updated[0, -1] = (output[0, -1].double() + delta).to(output.dtype)
            if expected_state is not None:
                applied = updated[0, -1].double()
                error = (lens_inverse @ (applied - expected_state)).abs().max()
                # The hook writes float32. Bound the induced error in the fitted coordinates.
                tolerance = (8 * torch.finfo(output.dtype).eps * applied.norm()
                             * torch.linalg.matrix_norm(lens_inverse, ord=2))
                require(error <= tolerance, f"Unexpected fitted coordinates after float32 edit: {error:g}")
                coordinate_error = round(float(error), 10)
            return updated

        with ExitStack() as stack:
            stack.callback(model.model.layers[site].register_forward_hook(edit).remove)
            cache = model.model(input_ids=ids, use_cache=True).cache
        return branches(cache), coordinate_error

    rows = []
    with torch.inference_mode():
        states, clean, winners = {}, {}, {}
        for key, ids in prefixes.items():
            captured = {}
            with ExitStack() as stack:
                capture_blocks(model, [site], captured, stack)
                cache = model.model(input_ids=ids, use_cache=True).cache
            states[key] = captured[site][0, -1].double().clone()
            clean[key] = branches(cache)
            winners[key] = {q: int(scores.argmax()) for q, scores in clean[key].items()}
            for q, suffix in suffixes.items():
                direct = model(input_ids=torch.cat((ids, suffix), dim=1), use_cache=False).logits[0, -1]
                require(torch.allclose(direct, clean[key][q], atol=4e-4, rtol=4e-5),
                        f"Prefix cache and direct clean readout disagree: {key}, {q}")

        # Estimate each basis using only clean cue states from its declared format.
        pca = {}
        for context in STEMS:
            panel = torch.stack([states[context, month] for month in MONTHS])
            _, singular, right = torch.linalg.svd(panel - panel.mean(dim=0), full_matrices=False)
            require(singular[1] > 0, f"Rank-two PCA is undefined for {context}")
            pca[context] = right[:2].T
        generator = torch.Generator().manual_seed(0)
        random_basis, _ = torch.linalg.qr(torch.randn((vectors.shape[1], 2), generator=generator, dtype=vectors.dtype))

        for context in STEMS:
            alternate = other(context)
            for source, target in permutations(MONTHS, 2):
                src, tgt = (context, source), (context, target)
                src_other, tgt_other = (alternate, source), (alternate, target)
                donor = states[tgt] - states[src]
                cross = states[tgt_other] - states[src_other]
                length, cross_length = donor.norm(), cross.norm()
                lens = vectors[[MONTHS.index(source), MONTHS.index(target)]].T
                inverse = torch.linalg.pinv(lens)
                displacements = arm_displacements(torch, donor, cross, lens, inverse, pca[alternate], random_basis)
                expected_states = {"lens_projection": states[tgt], "lens_complement": states[src]}
                geometry = {
                    "within_donor_norm": round(float(length), 8),
                    "lens_projection_norm": round(float(displacements["lens_projection"][0].norm()), 8),
                    "lens_complement_norm": round(float(displacements["lens_complement"][0].norm()), 8),
                    "other_donor_norm": round(float(cross_length), 8),
                    "donor_delta_cosine": round(float(donor @ cross / (length * cross_length)), 8),
                }
                for arm in ARMS:
                    delta, projection = displacements[arm]
                    logits, coordinate_error = ((clean[src], "") if delta is None else
                                                edited_branches(prefixes[src], delta, inverse, expected_states.get(arm)))
                    for q, scores in logits.items():
                        source_answer, target_answer = expected[source][q], expected[target][q]
                        winner = int(scores.argmax())
                        rows.append({
                            "model": name, "revision": revision, "context": context,
                            "delta_context": alternate if arm == "cross_format_delta" else context if delta is not None else "",
                            "basis_context": alternate if arm == "cross_format_pca2_projection" else "",
                            "source": source, "target": target, "arm": arm, "question": q, "block": site,
                            "cue_position": prefixes[src].shape[1] - 1, "other_cue_position": prefixes[src_other].shape[1] - 1,
                            "source_cue_id": cues[src], "target_cue_id": cues[tgt],
                            "other_source_cue_id": cues[src_other], "other_target_cue_id": cues[tgt_other],
                            **geometry,
                            "applied_norm": 0. if delta is None else round(float(delta.norm()), 8),
                            "projection_energy_fraction": "" if projection is None else round(float((projection.norm() / length) ** 2), 8),
                            "lens_coordinate_max_abs_error": coordinate_error,
                            "source_answer_id": source_answer, "target_answer_id": target_answer,
                            "source_clean_id": winners[src][q], "target_clean_id": winners[tgt][q],
                            "other_source_clean_id": winners[src_other][q], "other_target_clean_id": winners[tgt_other][q],
                            "winner_id": winner, "winner": tokenizer.decode([winner]),
                            "target_rank": 1 + int((scores > scores[target_answer]).sum()),
                            "target_minus_source_logit": round(float(scores[target_answer] - scores[source_answer]), 7),
                            "target_minus_winner_logit": round(float(scores[target_answer] - scores[winner]), 7),
                        })
            print(f"Finished 12 ordered pairs in {name} / {context}", flush=True)
    return rows


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def archive_rows():
    checksums = json.loads((ROOT / "data/checksums.json").read_bytes())
    require(file_digest(ARCHIVE) == checksums[ARCHIVE.name], "Unexpected prefix-transfer archive bytes")
    return read_csv(ARCHIVE)


def row_key(row):
    return tuple(row[field] for field in COMPARISONS)


def compare_run(archived, replayed):
    observed = {row_key(row): row for row in replayed}
    require(len(observed) == len(replayed) == len(archived), "Missing or duplicated replay rows")
    for ref in archived:
        case = row_key(ref)
        require(case in observed, f"Missing prefix-transfer condition: {case}")
        row = observed[case]
        require(row.keys() == ref.keys(), "Prefix-transfer CSV columns differ")
        for field, saved in ref.items():
            value = row[field]
            equal = isclose(float(value), float(saved), abs_tol=2e-4, rel_tol=2e-5) if field in MEASURES and value and saved else value == saved
            require(equal, f"{case} {field}: {value!r} vs {saved!r}")


def clean_eligible(row):
    return (int(row["source_answer_id"]) == int(row["source_clean_id"])
            and int(row["target_answer_id"]) == int(row["target_clean_id"]))


def designated_hit(row):
    return int(row["winner_id"]) == int(row["target_answer_id"])


def natural_agreement(row):
    return int(row["winner_id"]) == int(row["target_clean_id"])


def summary_rows(rows):
    expected = {(model, context, source, target, arm, q) for model, _, _ in MODELS.values()
                for context in STEMS for source, target in permutations(MONTHS, 2) for arm in ARMS for q in QUESTIONS}
    indexed = {row_key(row): row for row in rows}
    require(len(rows) == len(indexed) == len(expected) and set(indexed) == expected,
            "Incomplete or duplicate prefix-transfer conditions")

    # Group by ordered month pair before aggregating across branches or formats.
    groups = defaultdict(list)
    fixed_columns = ("revision", "block", "source_cue_id", "target_cue_id", "source_clean_id", "target_clean_id",
                     "source_answer_id", "target_answer_id", "other_source_clean_id", "other_target_clean_id")
    for key, row in indexed.items():
        model, context, source, target, arm, q = key
        clean_source = indexed[model, context, source, target, "source", q]
        clean_target = indexed[model, context, target, source, "source", q]
        alternate_source = indexed[model, other(context), source, target, "source", q]
        require(all(str(row[col]) == str(clean_source[col]) for col in fixed_columns),
                f"Inconsistent clean reference: {key}")
        require(int(clean_source["winner_id"]) == int(row["source_clean_id"])
                and int(clean_target["winner_id"]) == int(row["target_clean_id"])
                and int(alternate_source["source_clean_id"]) == int(row["other_source_clean_id"])
                and int(alternate_source["target_clean_id"]) == int(row["other_target_clean_id"])
                and row["target_answer_id"] == clean_target["source_answer_id"]
                and row["source_answer_id"] == alternate_source["source_answer_id"]
                and row["target_answer_id"] == alternate_source["target_answer_id"],
                f"Inconsistent clean winners or designated answers: {key}")
        groups[model, context, arm, q].append([row])
        if q == "report":
            groups[model, context, arm, "all_four"].append(
                [indexed[model, context, source, target, arm, question] for question in QUESTIONS])
            groups[model, context, arm, "report_and_successor"].append(
                [row, indexed[model, context, source, target, arm, "successor"]])

    for (model, context, arm, question), pairs in groups.items():
        clean = [pair for pair in pairs if all(map(clean_eligible, pair))]
        def counterparts(pair):
            return [indexed[model, other(context), row["source"], row["target"], arm, row["question"]] for row in pair]

        paired = [(pair, counterpart) for pair in clean if all(map(clean_eligible, counterpart := counterparts(pair)))]
        joint = question == "all_four"
        report_and_successor = question == "report_and_successor"
        energy = [float(pair[0]["projection_energy_fraction"]) for pair in pairs
                  if pair[0]["projection_energy_fraction"] != ""]
        yield {
            "model": model, "context": context, "arm": arm, "question": question, "all_pairs": len(pairs),
            "all_wins": sum(all(map(designated_hit, pair)) for pair in pairs),
            "natural_target_matches": sum(all(map(natural_agreement, pair)) for pair in pairs),
            "eligible_pairs": len(clean), "eligible_wins": sum(all(map(designated_hit, pair)) for pair in clean),
            "paired_clean_pairs": len(paired),
            "paired_clean_wins": sum(all(map(designated_hit, pair)) for pair, _ in paired),
            "paired_both_correct": sum(all(map(designated_hit, pair + counterpart)) for pair, counterpart in paired),
            "all_both_natural_matches": sum(all(map(natural_agreement, pair + counterparts(pair))) for pair in pairs),
            "eligible_report_without_any_function": sum(designated_hit(p[0]) and not any(map(designated_hit, p[1:])) for p in clean) if joint else "",
            "eligible_any_function_without_report": sum(not designated_hit(p[0]) and any(map(designated_hit, p[1:])) for p in clean) if joint else "",
            "eligible_report_only": sum(designated_hit(report) and not designated_hit(successor)
                                        for report, successor in clean) if report_and_successor else "",
            "eligible_successor_only": sum(designated_hit(successor) and not designated_hit(report)
                                           for report, successor in clean) if report_and_successor else "",
            "mean_projection_energy_fraction": round(sum(energy) / len(energy), 8) if energy else "",
        }


def print_summary(summary):
    for row in summary:
        print("{model} {context} {arm} {question}: {eligible_wins}/{eligible_pairs} clean-eligible; "
              "{all_wins}/{all_pairs} correct and {natural_target_matches}/{all_pairs} natural target matches; "
              "{paired_clean_wins}/{paired_clean_pairs} on the paired clean subset".format(**row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run both models from pinned local inputs.")
    mode.add_argument("--check", action="store_true", help="Check the saved summary and raw archive checksum.")
    mode.add_argument("--compare", type=Path, help="Compare a CPU replay against the raw archive.")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/evidence"))
    parser.add_argument("--fetch", action="store_true", help="Fetch the pinned calibration text if missing.")
    parser.add_argument("--output", type=Path, help="Write new raw measurements when running models.")
    parser.add_argument("--summary-output", type=Path, help="Write a new summary when running models.")
    args = parser.parse_args()
    if args.run:
        outputs = {path.resolve() for path in (args.output, args.summary_output) if path is not None}
        if (args.output is None or any(path.exists() for path in outputs)
                or args.summary_output is not None and len(outputs) != 2):
            parser.error("--run requires new, distinct output paths")
        rows = [row for short in MODELS for row in evaluate(short, args.scratch_dir, args.cache_dir, args.fetch)]
        summary = list(summary_rows(rows))
        atomic_write(args.output, render(rows))
        if args.summary_output:
            atomic_write(args.summary_output, render(summary))
    else:
        if args.output or args.summary_output:
            parser.error("--output and --summary-output belong to --run")
        rows = archive_rows()
        summary = list(summary_rows(rows))
        if args.compare:
            compare_run(rows, read_csv(args.compare))
            print(f"Matched {len(rows)} prefix-transfer readouts.")
        if args.check:
            require(render(summary) == SUMMARY.read_bytes(), "Stale prefix-transfer summary")
    print_summary(summary)


if __name__ == "__main__":
    main()
