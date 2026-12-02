"""Replace only cue-position keys and values before or after the weekday residual edit.

Layer indices through the patch block use the early donor. The edit hooks the
block output, after that block has computed its keys and values. All arms
retain the recipient chart, token positions, the preceding stem, and all four
independently supplied suffixes. Hybrid K/Vs are copied after prefix prefill.
"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from itertools import permutations
import json
from math import ceil, isclose, isfinite
from pathlib import Path

import context_codes as codes
from month_swap.replay import capture_blocks
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from prefix_matching import name_gap, outcome
from prefix_transfer import ROOT, clean_eligible, designated_hit, read_csv, render, row_key


ARCHIVE = ROOT / "data/cue-cache.csv"
SUMMARY = ROOT / "results/cue-cache.csv"
WITHIN = "within_context"
IMPORTED = "imported_context"
SOURCE = "no_edit"
TARGET = "clean_target"
TARGET_WITHIN = "target_early_within_late"
TARGET_IMPORTED = "target_early_imported_late"
SOURCE_TARGET = "source_early_target_late"
TARGET_SOURCE = "target_early_source_late"
ROUTES = {
    SOURCE: ("source", "source"), TARGET: ("target", "target"),
    WITHIN: ("source", "within_edit"), IMPORTED: ("source", "imported_edit"),
    SOURCE_TARGET: ("source", "target"), TARGET_SOURCE: ("target", "source"),
    TARGET_WITHIN: ("target", "within_edit"), TARGET_IMPORTED: ("target", "imported_edit"),
}
ROUTE_FIELDS = ("early_cue_kv", "later_cue_kv", "layer_count")
OUTCOME_FIELDS = (
    "winner_id", "winner", "target_rank", "strongest_other_id", "target_minus_strongest_other_logit",
    "winner_minus_runner_up_logit", "target_minus_source_logit", "source_rank", "source_minus_strongest_other_logit",
    "donor_pre_target_rank", "donor_pre_target_minus_strongest_other_logit",
)
LATE = ("post_c", "post_d")


def check_stem(left, right, position):
    require(len(left.layers) == len(right.layers), "Different cache layer counts")
    for a, b in zip(left.layers, right.layers, strict=True):
        for field in ("keys", "values"):
            x, y = getattr(a, field), getattr(b, field)
            require(x.ndim == 4 and x.shape == y.shape and position == x.shape[-2] - 1
                    and x[..., :position, :].equal(y[..., :position, :]), "Different pre-cue cache coordinates")


def cue_slice(layer, field, position):
    return getattr(layer, field)[..., position:position + 1, :]


def splice(early, late, block, position):
    """Return later cache copied independently, with only early cue K/Vs replaced."""
    check_stem(early, late, position)
    require(0 <= block < len(early.layers) - 1, "Empty early or later cache range")
    hybrid = deepcopy(late)
    for i, (a, b, mixed) in enumerate(zip(early.layers, late.layers, hybrid.layers, strict=True)):
        donor = a if i <= block else b
        for field in ("keys", "values"):
            destination = cue_slice(mixed, field, position)
            intended = cue_slice(donor, field, position)
            if i <= block:
                destination.copy_(intended)
            require(destination.equal(intended), f"Cue cache copy differs at block {i}")
    check_stem(late, hybrid, position)
    return hybrid


def check_residual_early(source, edited, block, position):
    check_stem(source, edited, position)
    for i, (a, b) in enumerate(zip(source.layers, edited.layers, strict=True)):
        if i > block:
            break
        for field in ("keys", "values"):
            require(cue_slice(a, field, position).equal(cue_slice(b, field, position)),
                    f"Residual edit unexpectedly changed early cue {field} at block {i}")


def later_relative_difference(edited, target, block, position):
    """Largest cue-only relative L2 discrepancy across later layer K/V tensors."""
    differences = []
    for a, b in zip(edited.layers[block + 1:], target.layers[block + 1:], strict=True):
        for field in ("keys", "values"):
            reference = cue_slice(b, field, position).double()
            delta = cue_slice(a, field, position).double() - reference
            norm = float(reference.norm())
            require(norm > 0, "Zero natural target cue tensor")
            differences.append(float(delta.norm()) / norm)
    return max(differences)


def measure(tokenizer, scores, source, target, donor_code, question):
    return {
        **outcome(tokenizer, scores, source, target),
        "source_rank": 1 + int((scores > scores[source]).sum()),
        "source_minus_strongest_other_logit": name_gap(scores, source),
        "donor_pre_target_rank": "" if question == "report" else 1 + int((scores > scores[donor_code]).sum()),
        "donor_pre_target_minus_strongest_other_logit": "" if question == "report" else name_gap(scores, donor_code),
    }


def evaluate(short, scratch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision, weights = MODELS[short]
    directory = scratch / "models" / short
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        expected_hash = weights if filename == "model.safetensors" else SOURCE_HASHES[f"models/{short}/{filename}"]
        require(file_digest(directory / filename) == expected_hash, f"Unexpected checkpoint file: {filename}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").cpu().eval().requires_grad_(False)
    prefixes, cues, suffixes, expected = codes.assertions_about_tokens(
        lambda text: tokenizer.encode(text, add_special_tokens=False))
    prefixes = {key: torch.tensor([ids]) for key, ids in prefixes.items()}
    suffixes = {q: torch.tensor([ids]) for q, ids in suffixes.items()}
    n_layers = len(model.model.layers)
    block = ceil(.38 * n_layers) - 1

    def branches(cache):
        return {q: model(input_ids=ids, cache=deepcopy(cache), use_cache=True).logits[0, -1].clone()
                for q, ids in suffixes.items()}

    def cue_cache(key, delta=None):
        applied = 0.

        def edit(_, __, output):
            nonlocal applied
            point = output[0, -1].double()
            updated = output.clone()
            updated[0, -1] = (point + delta).to(output.dtype)
            applied = float((updated[0, -1].double() - point).norm())
            return updated

        with ExitStack() as hooks:
            if delta is not None:
                hooks.callback(model.model.layers[block].register_forward_hook(edit).remove)
            cache = model.model(input_ids=prefixes[key][:, -1:], cache=deepcopy(stems[key[0]]), use_cache=True).cache
        if delta is not None:
            require(isclose(applied, float(delta.norm()), abs_tol=2e-5, rel_tol=2e-6), "Post-cast edit length differs")
        return cache, applied

    rows = []
    later_difference = {WITHIN: [], IMPORTED: []}
    with torch.inference_mode():
        stems = {ctx: model.model(input_ids=prefixes[ctx, codes.DAYS[0]][:, :-1], use_cache=True).cache
                 for ctx in codes.PRE}
        states, clean_cache, clean = {}, {}, {}
        for key, ids in prefixes.items():
            captured = {}
            with ExitStack() as hooks:
                capture_blocks(model, [block], captured, hooks)
                full = model.model(input_ids=ids, use_cache=True).cache
            states[key] = captured[block][0, -1].double().clone()
            clean_cache[key], _ = cue_cache(key)
            clean[key] = branches(full)

        for context in codes.PRE:
            donor = codes.other(context)
            for source, target in permutations(codes.DAYS, 2):
                src, tgt = (context, source), (context, target)
                position = prefixes[src].shape[1] - 1
                src_cache, tgt_cache = clean_cache[src], clean_cache[tgt]
                within = states[tgt] - states[src]
                imported = states[donor, target] - states[donor, source]
                within_norm, imported_norm = float(within.norm()), float(imported.norm())
                require(within_norm > 0 and imported_norm > 0, "Degenerate residual displacement")
                cosine = float((within @ imported) / (within_norm * imported_norm))
                within_cache, within_applied = cue_cache(src, within)
                imported_cache, imported_applied = cue_cache(src, imported)
                check_residual_early(src_cache, within_cache, block, position)
                check_residual_early(src_cache, imported_cache, block, position)
                for arm, cache in ((WITHIN, within_cache), (IMPORTED, imported_cache)):
                    later_difference[arm].append(later_relative_difference(cache, tgt_cache, block, position))
                outputs = {
                    SOURCE: clean[src], TARGET: clean[tgt],
                    WITHIN: branches(within_cache), IMPORTED: branches(imported_cache),
                    SOURCE_TARGET: branches(splice(src_cache, tgt_cache, block, position)),
                    TARGET_SOURCE: branches(splice(tgt_cache, src_cache, block, position)),
                    TARGET_WITHIN: branches(splice(tgt_cache, within_cache, block, position)),
                    TARGET_IMPORTED: branches(splice(tgt_cache, imported_cache, block, position)),
                }
                lengths = {WITHIN: within_applied, IMPORTED: imported_applied,
                           TARGET_WITHIN: within_applied, TARGET_IMPORTED: imported_applied}
                donor_code_id = expected[donor, target, "pre_code"]
                roles = codes.pre_code_roles(context, source, target)
                for arm, (early, late) in ROUTES.items():
                    for q, scores in outputs[arm].items():
                        source_id, target_id = expected[*src, q], expected[*tgt, q]
                        rows.append({
                            "model": name, "revision": revision, "context": context, "donor_context": donor,
                            "patch_context": donor if late == "imported_edit" else context if late == "within_edit" else "",
                            "source": source, "target": target, "arm": arm, "question": q, "post_context": codes.CHART[q],
                            "block": block, "cue_position": position, "source_cue_id": cues[source],
                            "target_cue_id": cues[target], **roles, "donor_pre_target_id": donor_code_id,
                            "source_answer": codes.answer(*src, q), "target_answer": codes.answer(*tgt, q),
                            "source_answer_id": source_id, "target_answer_id": target_id,
                            "source_clean_id": int(clean[src][q].argmax()), "target_clean_id": int(clean[tgt][q].argmax()),
                            "within_norm": within_norm, "imported_norm": imported_norm,
                            "applied_norm": lengths.get(arm, 0.), "delta_cosine": cosine,
                            **measure(tokenizer, scores, source_id, target_id, donor_code_id, q),
                            "early_cue_kv": early, "later_cue_kv": late, "layer_count": n_layers,
                        })
            print(f"{name} / chart {context}: 12 ordered pairs", flush=True)
    for arm, distances in later_difference.items():
        print(f"{name}, {arm}: maximum later-relative K/V discrepancy from natural target "
              f"{max(distances):.8g}", flush=True)
    return rows


def checked_index(rows):
    index = {row_key(r): r for r in rows}
    expected = {(model, context, source, target, arm, q) for model, _, _ in MODELS.values()
                for context in codes.PRE for source, target in permutations(codes.DAYS, 2)
                for arm in ROUTES for q in codes.SUFFIXES}
    require(len(index) == len(rows) and index.keys() == expected, "Incomplete or duplicate cue-cache measurements")
    return index


def validate(rows, frozen):
    index = checked_index(rows)
    original = {row_key(row): row for row in frozen}
    native = []
    for key, row in index.items():
        *case, arm, q = key
        early, late = ROUTES[arm]
        layer_count = int(row["layer_count"])
        block = int(row["block"])
        require(row["early_cue_kv"] == early and row["later_cue_kv"] == late
                and 0 <= block == ceil(.38 * layer_count) - 1 < layer_count - 1,
                f"Wrong cue-cache composition: {key}")
        base_arm = arm if arm in codes.ARMS else WITHIN if late == "within_edit" else IMPORTED if late == "imported_edit" else SOURCE
        ref = original[*case, base_arm, q]
        if arm in codes.ARMS:
            native.append({field: row[field] for field in ref})
        for field in ref.keys() - set(OUTCOME_FIELDS) - {"arm"}:
            if field in codes.NUMERIC:
                equal = isclose(float(row[field]), float(ref[field]), abs_tol=2e-4, rel_tol=2e-5)
            else:
                equal = row[field] == ref[field]
            require(equal, f"Pre-edit coordinates or controls differ for {key}, {field}")
        for field in codes.NUMERIC:
            require(row[field] == "" or isfinite(float(row[field])), f"Nonfinite value for {key}, {field}")
        gap = float(row["target_minus_strongest_other_logit"])
        require((gap > 0) == designated_hit(row) or gap == 0, f"Naming/rank inconsistency: {key}")
    codes.compare_run(frozen, native)
    return index


def summary_rows(index):
    for model, _, _ in MODELS.values():
        for context in codes.PRE:
            for source, target in permutations(codes.DAYS, 2):
                case = model, context, source, target
                names = {arm: index[*case, arm, "report"] for arm in ROUTES}
                for q in LATE:
                    late = {arm: index[*case, arm, q] for arm in ROUTES}
                    ref = late[SOURCE]
                    row = {k: ref[k] for k in ("model", "context", "source", "target", "question", "post_context",
                                              "source_answer", "target_answer", "source_clean_id", "target_clean_id")}
                    row.update(eligible_late=int(clean_eligible(ref)), eligible_name=int(clean_eligible(names[SOURCE])))
                    for arm in ROUTES:
                        item, name = late[arm], names[arm]
                        row[f"{arm}_name_win"] = int(designated_hit(name))
                        row[f"{arm}_late_win"] = int(designated_hit(item))
                        row[f"{arm}_late_token"] = item["winner"]
                        row[f"{arm}_late_gap"] = item["target_minus_strongest_other_logit"]
                    for arm in (WITHIN, IMPORTED):
                        row[f"{arm}_eligible_named_miss"] = int(
                            row["eligible_late"] and row["eligible_name"] and designated_hit(names[arm])
                            and not designated_hit(late[arm]))
                    yield row


def compare_run(frozen, replayed):
    index = checked_index(replayed)
    checked_index(frozen)
    for row in frozen:
        key = row_key(row)
        measured = index[key]
        require(measured.keys() == row.keys(), f"Replay fields differ for {key}")
        for field, saved in row.items():
            current = measured[field]
            if field in codes.NUMERIC and saved != "" and current != "":
                equal = isclose(float(saved), float(current), abs_tol=2e-4, rel_tol=2e-5)
            else:
                equal = saved == current
            require(equal, f"Replay differs for {key}, {field}: {current!r} vs {saved!r}")


def print_summary(summary):
    for original, rescue in ((WITHIN, TARGET_WITHIN), (IMPORTED, TARGET_IMPORTED)):
        eligible = [r for r in summary if r["eligible_late"] and r["eligible_name"] and r[f"{original}_name_win"]]
        failures = [r for r in eligible if r[f"{original}_eligible_named_miss"]]
        successes = [r for r in eligible if r[f"{original}_late_win"]]
        print(f"{original}: early-target replacement restores "
              f"{sum(r[f'{rescue}_late_win'] and r[f'{rescue}_name_win'] for r in failures)}/{len(failures)} "
              f"eligible named misses and preserves "
              f"{sum(r[f'{rescue}_late_win'] and r[f'{rescue}_name_win'] for r in successes)}/{len(successes)} "
              "eligible named successes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run the CPU experiment from pinned local checkpoints.")
    mode.add_argument("--check", action="store_true", help="Verify the frozen archive checksum and summary.")
    mode.add_argument("--compare", type=Path, help="Compare a CPU replay with the frozen archive.")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    frozen = codes.archive_rows()
    if args.run:
        outputs = {path.resolve() for path in (args.output, args.summary_output) if path is not None}
        if args.output is None or any(path.exists() for path in outputs) or args.summary_output and len(outputs) != 2:
            parser.error("--run requires new, distinct output paths")
        rows = [row for short in MODELS for row in evaluate(short, args.scratch_dir)]
        rows = [{field: str(value) for field, value in row.items()} for row in rows]
        summary = list(summary_rows(validate(rows, frozen)))
        atomic_write(args.output, render(rows))
        if args.summary_output:
            atomic_write(args.summary_output, render(summary))
    else:
        if args.output or args.summary_output:
            parser.error("--output and --summary-output belong to --run")
        checksums = json.loads((ROOT / "data/checksums.json").read_bytes())
        expected = checksums[ARCHIVE.name]
        require(file_digest(ARCHIVE) == expected, "Unexpected cue-cache archive bytes")
        rows = read_csv(ARCHIVE)
        summary = list(summary_rows(validate(rows, frozen)))
        require(render(summary) == SUMMARY.read_bytes(), "Stale cue-cache summary")
        if args.compare:
            replayed = read_csv(args.compare)
            validate(replayed, frozen)
            compare_run(rows, replayed)
    print_summary(summary)


if __name__ == "__main__":
    main()
