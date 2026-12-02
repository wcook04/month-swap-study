"""Compare equal-length month projections and donor edits matched on naming confidence."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from itertools import permutations
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from typing import NamedTuple

from month_swap.replay import CALIBRATION, capture_blocks, fit_directions
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from prefix_transfer import (
    MONTHS, QUESTIONS, ROOT, STEMS, archive_rows as transfer_rows, arm_displacements, branch_tokens,
    clean_eligible, designated_hit, natural_agreement, other, read_csv, read_targets, render, row_key,
)


DOSES = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)
MARGIN_TOLERANCE = .03
BISECTION_STEPS = 16
PROJECTIONS = {
    "lens": "lens_projection",
    "pca": "cross_format_pca2_projection",
    "random": "random2_projection_seed0",
}
LENGTHS = ("lens", "pca")
PROJECTION_ARMS = {f"{direction}_at_{length}_length": (direction, length)
                   for length in LENGTHS for direction in PROJECTIONS}
IMPORTED = "imported_donor"
MATCHED = "naming_matched_donor"
ARMS = (*PROJECTION_ARMS, IMPORTED, MATCHED)
ARCHIVE = ROOT / "data/prefix-matching.csv"
SUMMARY = ROOT / "results/prefix-matching.csv"
NUMERIC = (
    "native_norm", "requested_norm", "achieved_norm", "multiplier", "reference_name_gap",
    "candidate_dose", "candidate_name_gap", "target_minus_strongest_other_logit",
    "winner_minus_runner_up_logit", "target_minus_source_logit",
)


class Match(NamedTuple):
    status: str
    method: str
    dose: float | None
    gap: float | None
    grid: list
    refinements: list


def match_dose(reference, probe):
    """Evaluate all grid points, then bisect the first sampled crossing in dose order."""
    if reference <= 0:
        return Match("nonwinning_reference", "", None, None, [], [])
    grid = [(dose, probe(dose)) for dose in DOSES]
    require(all(isfinite(gap) for _, gap in grid), "Nonfinite naming gap on dose grid")
    refinements = []
    for low, high in zip(grid, grid[1:]):
        if low[1] == reference:
            return Match("matched", "exact_grid", *low, grid, refinements)
        if (low[1] < reference < high[1]) or (high[1] < reference < low[1]):
            initial = min((low, high), key=lambda point: (abs(point[1] - reference), point[0]))
            best = initial
            for _ in range(BISECTION_STEPS):
                dose = (low[0] + high[0]) / 2
                trial = dose, probe(dose)
                require(isfinite(trial[1]), "Nonfinite naming gap in bisection")
                refinements.append(trial)
                best = min((best, trial), key=lambda point: (abs(point[1] - reference), point[0]))
                if trial[1] > 0 and abs(trial[1] - reference) <= MARGIN_TOLERANCE:
                    return Match("matched", "bisection", *trial, grid, refinements)
                if (trial[1] < reference) == (low[1] < reference):
                    low = trial
                else:
                    high = trial
            if best[1] > 0 and abs(best[1] - reference) <= MARGIN_TOLERANCE:
                return Match("matched", "bracket_evaluated_hit", *best, grid, refinements)
            return Match("bisection_exhausted", "bisection", *best, grid, refinements)
    best = min(grid, key=lambda point: (abs(point[1] - reference), point[0]))
    if best[1] > 0 and abs(best[1] - reference) <= MARGIN_TOLERANCE:
        method = "exact_grid" if best[1] == reference else "grid_tolerance"
        return Match("matched", method, *best, grid, refinements)
    return Match("no_sampled_bracket", "", *best, grid, refinements)


def float_csv(value):
    return "" if value is None else value


def name_gap(scores, token):
    values, ids = scores.topk(2)
    other_score = values[1] if int(ids[0]) == token else values[0]
    return float(scores[token] - other_score)


def outcome(tokenizer, scores, source_answer, target_answer):
    winner = int(scores.argmax())
    values, ids = scores.topk(2)
    return {
        "winner_id": winner, "winner": tokenizer.decode([winner]),
        "target_rank": 1 + int((scores > scores[target_answer]).sum()),
        "strongest_other_id": int(ids[1] if int(ids[0]) == target_answer else ids[0]),
        "target_minus_strongest_other_logit": name_gap(scores, target_answer),
        "winner_minus_runner_up_logit": float(values[0] - values[1]),
        "target_minus_source_logit": float(scores[target_answer] - scores[source_answer]),
    }


def check_native(reference, geometry, measured, key):
    for field, number in geometry.items():
        require(isclose(float(reference[field]), number, abs_tol=2e-4, rel_tol=2e-5),
                f"Native {key} disagrees with v0.1.5 {field}: {number} vs {reference[field]}")
    for field in ("winner_id", "target_rank"):
        require(int(reference[field]) == measured[field],
                f"Native {key} disagrees with v0.1.5 {field}: {measured[field]} vs {reference[field]}")
    require(isclose(float(reference["target_minus_source_logit"]), measured["target_minus_source_logit"],
                    abs_tol=2e-4, rel_tol=2e-5), f"Native {key} disagrees with v0.1.5 target–source margin")
    require(isclose(float(reference["target_minus_winner_logit"]),
                    min(0., measured["target_minus_strongest_other_logit"]), abs_tol=2e-4, rel_tol=2e-5),
            f"Native {key} disagrees with v0.1.5 target–winner margin")


def evaluate(short, scratch, evidence, fetch, archived):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision, weights = MODELS[short]
    directory = scratch / "models" / short
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        expected = weights if filename == "model.safetensors" else SOURCE_HASHES[f"models/{short}/{filename}"]
        require(file_digest(directory / filename) == expected, f"Unexpected checkpoint file: {filename}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").cpu().eval().requires_grad_(False)

    prefixes, cues, suffixes = branch_tokens(lambda text: tokenizer.encode(text, add_special_tokens=False))
    prefixes = {key: torch.tensor([ids]) for key, ids in prefixes.items()}
    suffixes = {question: torch.tensor([ids]) for question, ids in suffixes.items()}
    site = ceil(.38 * len(model.model.layers)) - 1
    vectors = fit_directions(torch, tokenizer, model, [site], [cues["full_name", m] for m in MONTHS],
                             CALIBRATION.read(evidence, fetch))[0].double()
    expected = read_targets(tokenizer)
    for month in MONTHS:
        expected[month]["report"] = cues["full_name", month]

    def branch(cache, question):
        return model(input_ids=suffixes[question], cache=deepcopy(cache), use_cache=True).logits[0, -1].clone()

    def branches(cache, source, target):
        return {q: outcome(tokenizer, branch(cache, q), expected[source][q], expected[target][q]) for q in QUESTIONS}

    stems = {}

    def cue_cache(key, delta):
        achieved = 0.

        def edit(_, __, output):
            nonlocal achieved
            updated = output.clone()
            state = output[0, -1].double()
            updated[0, -1] = (state + delta).to(output.dtype)
            achieved = float((updated[0, -1].double() - state).norm())
            return updated

        with ExitStack() as stack:
            if delta is not None:
                stack.callback(model.model.layers[site].register_forward_hook(edit).remove)
            cache = model.model(input_ids=prefixes[key][:, -1:], cache=deepcopy(stems[key[0]]), use_cache=True).cache
        return cache, achieved

    def run_arm(key, source, target, delta):
        cache, achieved = cue_cache(key, delta)
        return achieved, branches(cache, source, target)

    rows = []
    with torch.inference_mode():
        states, clean = {}, {}
        for context in STEMS:
            ids = prefixes[context, MONTHS[0]][:, :-1]
            stems[context] = model.model(input_ids=ids, use_cache=True).cache
        for key, ids in prefixes.items():
            captured = {}
            with ExitStack() as stack:
                capture_blocks(model, [site], captured, stack)
                full = model.model(input_ids=ids, use_cache=True).cache
            states[key] = captured[site][0, -1].double().clone()
            cached, _ = cue_cache(key, None)
            clean[key] = {}
            for q in QUESTIONS:
                scores = branch(cached, q)
                require(torch.allclose(scores, branch(full, q), atol=4e-4, rtol=4e-5),
                        f"Shared stem cache disagrees with full prefix: {key}, {q}")
                clean[key][q] = int(scores.argmax())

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
                donor = states[tgt] - states[src]
                imported = states[alternate, target] - states[alternate, source]
                lens = vectors[[MONTHS.index(source), MONTHS.index(target)]].T
                displacements = arm_displacements(torch, donor, imported, lens, torch.linalg.pinv(lens),
                                                  pca[alternate], random_basis)
                deltas = {key: displacements[old][0] for key, old in PROJECTIONS.items()}
                norms = {key: float(delta.norm()) for key, delta in deltas.items()}
                require(all(n > 0 for n in norms.values()), "Degenerate native projection")
                geometry = {"within_donor_norm": float(donor.norm()), "other_donor_norm": float(imported.norm()),
                            "lens_projection_norm": norms["lens"]}

                def verify(old_arm, outcomes, norm):
                    for q, values in outcomes.items():
                        key = name, context, source, target, old_arm, q
                        reference = archived[key]
                        require(int(reference["source_clean_id"]) == clean[src][q]
                                and int(reference["target_clean_id"]) == clean[tgt][q],
                                f"Clean winner changed at {key}")
                        check_native(reference, {**geometry, "applied_norm": norm}, values, key)

                def record(arm, direction, length, native, scale, achieved, outputs, match=None, reference=None):
                    for q in QUESTIONS:
                        blank = dict.fromkeys(("winner_id", "winner", "target_rank", "strongest_other_id",
                                               "target_minus_strongest_other_logit", "winner_minus_runner_up_logit",
                                               "target_minus_source_logit"), "")
                        rows.append({
                            "model": name, "revision": revision, "context": context, "source": source, "target": target,
                            "arm": arm, "question": q, "block": site, "direction": direction, "length_source": length,
                            "native_norm": native, "requested_norm": "" if scale is None else native * scale,
                            "achieved_norm": float_csv(achieved), "multiplier": float_csv(scale),
                            "match_status": "" if match is None else match.status,
                            "match_method": "" if match is None else match.method,
                            "reference_name_gap": float_csv(reference),
                            "candidate_dose": "" if match is None else float_csv(match.dose),
                            "candidate_name_gap": "" if match is None else float_csv(match.gap),
                            "grid_name_gaps": "" if match is None else json.dumps(match.grid, separators=(",", ":")),
                            "bisection_name_gaps": "" if match is None else json.dumps(match.refinements, separators=(",", ":")),
                            "source_answer_id": expected[source][q], "target_answer_id": expected[target][q],
                            "source_clean_id": clean[src][q], "target_clean_id": clean[tgt][q],
                            **outputs.get(q, blank),
                        })

                for arm, (direction, length) in PROJECTION_ARMS.items():
                    scale = norms[length] / norms[direction]
                    achieved, outputs = run_arm(src, source, target, deltas[direction] * scale)
                    require(isclose(achieved, norms[length], abs_tol=2e-5, rel_tol=2e-6),
                            f"Actual cast patch length disagrees with requested length: {arm}")
                    if direction == length:
                        verify(PROJECTIONS[direction], outputs, achieved)
                    record(arm, direction, length, norms[direction], scale, achieved, outputs)
                achieved_random, native_random = run_arm(src, source, target, deltas["random"])
                verify(PROJECTIONS["random"], native_random, achieved_random)

                cross_cache, achieved_cross = cue_cache(src, imported)
                target_name = expected[target]["report"]
                reference = name_gap(branch(cross_cache, "report"), target_name)

                def probe(dose):
                    cache, _ = cue_cache(src, donor * dose)
                    return name_gap(branch(cache, "report"), target_name)

                eligible = (clean[src]["report"] == expected[source]["report"] and clean[tgt]["report"] == target_name)
                match = (match_dose(reference, probe) if eligible else
                         Match("ineligible_clean_name", "", None, None, [], []))
                cross_outputs = branches(cross_cache, source, target)
                verify("cross_format_delta", cross_outputs, achieved_cross)
                record(IMPORTED, "other_format_donor", "native", geometry["other_donor_norm"], 1.,
                       achieved_cross, cross_outputs, match, reference)
                if match.status == "matched":
                    achieved, outputs = run_arm(src, source, target, donor * match.dose)
                    measured_gap = outputs["report"]["target_minus_strongest_other_logit"]
                    require(isclose(measured_gap, match.gap, abs_tol=2e-5)
                            and abs(measured_gap - reference) <= MARGIN_TOLERANCE
                            and outputs["report"]["winner_id"] == target_name,
                            "Actual matched naming outcome differs from the confirmed probe")
                    record(MATCHED, "recipient_donor", "name_gap", geometry["within_donor_norm"], match.dose,
                           achieved, outputs, match, reference)
                else:
                    record(MATCHED, "recipient_donor", "name_gap", geometry["within_donor_norm"], None,
                           None, {}, match, reference)
            print(f"Finished 12 ordered pairs in {name} / {context}", flush=True)
    return rows


BRANCH_SETS = {**{q: (q,) for q in QUESTIONS}, "report_and_successor": ("report", "successor"),
               "all_four": tuple(QUESTIONS)}
COMPARATOR = {arm: f"lens_at_{length}_length" for arm, (direction, length) in PROJECTION_ARMS.items()
              if direction != "lens"}
COMPARATOR.update({IMPORTED: MATCHED, MATCHED: IMPORTED})


def measured(panel):
    return all(row["winner_id"] != "" for row in panel)


def panel_wins(panel):
    return measured(panel) and all(map(designated_hit, panel))


def summary_rows(rows):
    index = {row_key(row): row for row in rows}
    expected = {(model, context, source, target, arm, q) for model, _, _ in MODELS.values()
                for context in STEMS for source, target in permutations(MONTHS, 2) for arm in ARMS for q in QUESTIONS}
    require(len(index) == len(rows) == len(expected) and set(index) == expected,
            "Incomplete or duplicate matched-prefix conditions")
    groups = defaultdict(list)
    for model, _, _ in MODELS.values():
        for context in STEMS:
            for source, target in permutations(MONTHS, 2):
                prefix_key = model, context, source, target
                for q in QUESTIONS:
                    refs = {tuple(index[*prefix_key, arm, q][field] for field in
                                  ("source_answer_id", "target_answer_id", "source_clean_id", "target_clean_id"))
                            for arm in ARMS}
                    require(len(refs) == 1, f"Inconsistent clean references at {prefix_key}, {q}")
                for arm in ARMS:
                    for question, qs in BRANCH_SETS.items():
                        panel = [index[*prefix_key, arm, q] for q in qs]
                        comparator = COMPARATOR.get(arm)
                        comparison = [index[*prefix_key, comparator, q] for q in qs] if comparator else []
                        for group_key in ((model, context), ("all", "all")):
                            groups[*group_key, arm, question].append((panel, comparison))

    for (model, context, arm, question), trials in groups.items():
        eligible = [(panel, comparison) for panel, comparison in trials if all(map(clean_eligible, panel))]
        paired = [(panel, comparison) for panel, comparison in eligible if comparison and measured(panel) and measured(comparison)]
        joint_report = question == "report_and_successor"
        confidence = [float(panel[0]["target_minus_strongest_other_logit"])
                      for panel, _ in eligible if question in QUESTIONS and measured(panel)]
        paired_gap = [float(panel[0]["target_minus_strongest_other_logit"]) -
                      float(comparison[0]["target_minus_strongest_other_logit"])
                      for panel, comparison in paired if question in QUESTIONS]
        yield {
            "model": model, "context": context, "arm": arm, "question": question,
            "pairs": len(trials), "measured_pairs": sum(measured(panel) for panel, _ in trials),
            "all_wins": sum(panel_wins(panel) for panel, _ in trials),
            "natural_target_matches": sum(measured(panel) and all(map(natural_agreement, panel)) for panel, _ in trials),
            "eligible_pairs": len(eligible), "eligible_measured_pairs": sum(measured(panel) for panel, _ in eligible),
            "eligible_wins": sum(panel_wins(panel) for panel, _ in eligible),
            "eligible_report_only": sum(measured(p) and designated_hit(p[0]) and not designated_hit(p[1])
                                        for p, _ in eligible) if joint_report else "",
            "eligible_successor_only": sum(measured(p) and not designated_hit(p[0]) and designated_hit(p[1])
                                           for p, _ in eligible) if joint_report else "",
            "name_matches": sum(panel[0]["match_status"] == "matched" for panel, _ in trials)
                            if arm in (IMPORTED, MATCHED) else "",
            "comparator": COMPARATOR.get(arm, ""), "paired_eligible_pairs": len(paired),
            "paired_arm_wins": sum(panel_wins(p) for p, _ in paired),
            "paired_comparator_wins": sum(panel_wins(c) for _, c in paired),
            "paired_both_win": sum(panel_wins(p) and panel_wins(c) for p, c in paired),
            "paired_arm_only": sum(panel_wins(p) and not panel_wins(c) for p, c in paired),
            "paired_comparator_only": sum(not panel_wins(p) and panel_wins(c) for p, c in paired),
            "mean_eligible_target_gap": round(sum(confidence) / len(confidence), 8) if confidence else "",
            "mean_paired_target_gap_difference": round(sum(paired_gap) / len(paired_gap), 8) if paired_gap else "",
        }


def archive_rows():
    checksums = json.loads((ROOT / "data/checksums.json").read_bytes())
    require(file_digest(ARCHIVE) == checksums[ARCHIVE.name], "Unexpected prefix-matching archive bytes")
    return read_csv(ARCHIVE)


def compare_run(archived, replayed):
    observed = {row_key(r): r for r in replayed}
    require(len(observed) == len(archived) == len(replayed), "Missing or duplicate replay cases")
    for ref in archived:
        key = row_key(ref)
        require(key in observed and observed[key].keys() == ref.keys(), f"Missing replay case or fields: {key}")
        for field, saved in ref.items():
            value = observed[key][field]
            if field in NUMERIC and value != "" and saved != "":
                equal = isclose(float(value), float(saved), abs_tol=2e-4, rel_tol=2e-5)
            elif field in ("grid_name_gaps", "bisection_name_gaps") and value != "" and saved != "":
                left, right = json.loads(value), json.loads(saved)
                equal = len(left) == len(right) and all(a[0] == b[0] and isclose(a[1], b[1], abs_tol=2e-4, rel_tol=2e-5)
                                                       for a, b in zip(left, right))
            else:
                equal = value == saved
            require(equal, f"{key} {field}: {value!r} vs {saved!r}")


def print_summary(summary):
    for row in summary:
        print("{model} {context} {arm} {question}: {eligible_wins}/{eligible_measured_pairs} measured clean-eligible, "
              "{eligible_pairs} eligible total, {natural_target_matches}/{measured_pairs} match natural winner".format(**row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run both CPU models using pinned inputs.")
    mode.add_argument("--check", action="store_true", help="Verify the raw archive checksum and saved summary.")
    mode.add_argument("--compare", type=Path, help="Compare a CPU replay against the raw archive.")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/evidence"))
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned calibration text.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if args.run:
        outputs = {path.resolve() for path in (args.output, args.summary_output) if path is not None}
        if (args.output is None or any(path.exists() for path in outputs)
                or args.summary_output is not None and len(outputs) != 2):
            parser.error("--run requires new, distinct output paths")
        references = {row_key(row): row for row in transfer_rows()}
        rows = [row for model in MODELS for row in evaluate(model, args.scratch_dir, args.cache_dir, args.fetch, references)]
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
            print(f"Matched {len(rows)} prefix-matching readouts.")
        if args.check:
            require(render(summary) == SUMMARY.read_bytes(), "Stale prefix-matching summary")
    print_summary(summary)


if __name__ == "__main__":
    main()
