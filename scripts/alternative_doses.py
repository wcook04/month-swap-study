"""Replay every sampled naming-match crossing on the frozen within-format dose grid.

Each exact grid root is a singleton, emitted once, including at the terminal
dose. Adjacent intervals with an exact endpoint are excluded from strict
crossings. A grid-tolerance fallback retains the original design's choice
when there are neither exact grid roots nor strict crossings.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from math import ceil, isclose, isfinite
from pathlib import Path

from month_swap.replay import capture_blocks
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from prefix_matching import (
    BISECTION_STEPS, DOSES, IMPORTED, MATCHED, MARGIN_TOLERANCE, Match,
    archive_rows as frozen_rows, match_dose, name_gap, outcome,
)
from prefix_transfer import (
    MONTHS, QUESTIONS, ROOT, STEMS, branch_tokens, clean_eligible, designated_hit,
    other, read_csv, read_targets, render,
)


ARCHIVE = ROOT / "data/alternative-doses.csv"
SUMMARY = ROOT / "results/alternative-doses.csv"
PREFIX = ("model", "context", "source", "target")
FUNCTIONS = tuple(q for q in QUESTIONS if q != "report")
ANSWER_FIELDS = ("source_answer_id", "target_answer_id", "source_clean_id", "target_clean_id")
OUTCOME_FIELDS = (
    "winner_id", "winner", "target_rank", "strongest_other_id", "target_minus_strongest_other_logit",
    "winner_minus_runner_up_logit", "target_minus_source_logit",
)
NUMERIC = ("reference_name_gap", "candidate_name_gap", "achieved_norm", *OUTCOME_FIELDS[4:])


def close(a, b):
    return isclose(float(a), float(b), abs_tol=2e-4, rel_tol=2e-5)


def prefix_key(row):
    return tuple(row[f] for f in PREFIX)


def panels(rows):
    grouped = defaultdict(dict)
    for row in rows:
        if row["arm"] in (MATCHED, IMPORTED):
            grouped[prefix_key(row)][row["arm"], row["question"]] = row
    return grouped


def brackets(reference, grid):
    for i, point in enumerate(grid):
        if point[1] == reference:
            yield point, point
        if i + 1 < len(grid):
            following = grid[i + 1]
            if min(point[1], following[1]) < reference < max(point[1], following[1]):
                yield point, following


def refine(reference, low, high, probe):
    if low == high:
        return Match("matched", "exact_grid", *low, [], [])
    best = min((low, high), key=lambda p: (abs(p[1] - reference), p[0]))
    steps = []
    for _ in range(BISECTION_STEPS):
        dose = (low[0] + high[0]) / 2
        trial = dose, probe(dose)
        require(isfinite(trial[1]), "Nonfinite naming bisection")
        steps.append(trial)
        best = min((best, trial), key=lambda p: (abs(p[1] - reference), p[0]))
        if trial[1] > 0 and abs(trial[1] - reference) <= MARGIN_TOLERANCE:
            return Match("matched", "bisection", *trial, [], steps)
        if (trial[1] < reference) == (low[1] < reference):
            low = trial
        else:
            high = trial
    if best[1] > 0 and abs(best[1] - reference) <= MARGIN_TOLERANCE:
        return Match("matched", "bracket_evaluated_hit", *best, [], steps)
    return Match("bisection_exhausted", "bisection", *best, [], steps)


def check_first(rows, panel):
    for row in rows:
        expected = panel[MATCHED, row["question"]]
        for field in (*ANSWER_FIELDS, "match_status", "match_method", "candidate_dose",
                      "candidate_name_gap", "achieved_norm", *OUTCOME_FIELDS):
            actual, saved = row[field], expected[field]
            same = close(actual, saved) if field in NUMERIC and actual != "" and saved != "" else str(actual) == saved
            require(same, f"Earliest replay differs at {prefix_key(row)}, {row['question']}, {field}: {actual} vs {saved}")


def evaluate(short, scratch, source_panels):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision, weights = MODELS[short]
    directory = scratch / "models" / short
    for file in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        expected_hash = weights if file == "model.safetensors" else SOURCE_HASHES[f"models/{short}/{file}"]
        require(file_digest(directory / file) == expected_hash, f"Unexpected checkpoint file: {file}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").cpu().eval().requires_grad_(False)
    prefixes, cues, suffixes = branch_tokens(lambda text: tokenizer.encode(text, add_special_tokens=False))
    prefixes = {key: torch.tensor([ids]) for key, ids in prefixes.items()}
    suffixes = {q: torch.tensor([ids]) for q, ids in suffixes.items()}
    site = ceil(.38 * len(model.model.layers)) - 1
    expected = read_targets(tokenizer)
    for month in MONTHS:
        expected[month]["report"] = cues["full_name", month]

    def branch(cache, q):
        return model(input_ids=suffixes[q], cache=deepcopy(cache), use_cache=True).logits[0, -1].clone()

    def cue_cache(key, delta=None):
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

    rows = []
    with torch.inference_mode():
        stems = {ctx: model.model(input_ids=prefixes[ctx, MONTHS[0]][:, :-1], use_cache=True).cache for ctx in STEMS}
        states, clean = {}, {}
        for key, ids in prefixes.items():
            captured = {}
            with ExitStack() as stack:
                capture_blocks(model, [site], captured, stack)
                full_cache = model.model(input_ids=ids, use_cache=True).cache
            states[key] = captured[site][0, -1].double().clone()
            cached, _ = cue_cache(key)
            clean[key] = {}
            for q in QUESTIONS:
                scores = branch(cached, q)
                require(torch.allclose(scores, branch(full_cache, q), atol=4e-4, rtol=4e-5),
                        f"Shared stem cache disagrees with full prefix: {key}, {q}")
                clean[key][q] = int(scores.argmax())

        for key, panel in source_panels.items():
            model_name, context, source, target = key
            if model_name != name:
                continue
            src, tgt = (context, source), (context, target)
            donor = states[tgt] - states[src]
            imported = states[other(context), target] - states[other(context), source]
            frozen = panel[MATCHED, "report"]
            require(frozen["revision"] == revision and int(frozen["block"]) == site
                    and close(frozen["native_norm"], donor.norm()), f"Frozen geometry disagrees for {key}")
            target_name = expected[target]["report"]
            imported_cache, _ = cue_cache(src, imported)
            reference = name_gap(branch(imported_cache, "report"), target_name)
            require(close(reference, frozen["reference_name_gap"]), f"Frozen reference differs for {key}")
            # Freeze grid and target margin to the published design after independent replay checks.
            reference = float(frozen["reference_name_gap"])
            grid = [tuple(point) for point in json.loads(frozen["grid_name_gaps"])] if frozen["grid_name_gaps"] else []

            probes = {}

            def probe(dose):
                if dose in probes:
                    return probes[dose]
                cache, _ = cue_cache(src, donor * dose)
                probes[dose] = name_gap(branch(cache, "report"), target_name)
                return probes[dose]

            if grid:
                require(tuple(d for d, _ in grid) == DOSES
                        and all(close(probe(d), gap) for d, gap in grid), f"Frozen grid disagrees for {key}")
            intervals = list(brackets(reference, grid))
            attempts = [(lo[0], hi[0], refine(reference, lo, hi, probe)) for lo, hi in intervals]
            if not attempts:
                match = match_dose(reference, probe) if grid else Match(frozen["match_status"], "", None, None, [], [])
                attempts.append(("", "", match))
            for i, (lo, hi, match) in enumerate(attempts):
                results = {}
                achieved = ""
                if match.status == "matched":
                    cache, achieved = cue_cache(src, donor * match.dose)
                    results = {q: outcome(tokenizer, branch(cache, q), expected[source][q], expected[target][q])
                               for q in QUESTIONS}
                    naming = results["report"]
                    gap = naming["target_minus_strongest_other_logit"]
                    require(gap > 0 and abs(gap - reference) <= MARGIN_TOLERANCE
                            and close(gap, match.gap) and naming["winner_id"] == target_name,
                            f"Selected dose does not reproduce positive name match at {key}, {match.dose}")
                attempt_rows = [{
                    **dict(zip(PREFIX, key, strict=True)), "revision": revision, "block": site,
                    "root_index": i + 1 if intervals or match.status == "matched" else 0,
                    "bracket_low": lo, "bracket_high": hi, "question": q, "reference_name_gap": reference,
                    "match_status": match.status, "match_method": match.method,
                    "candidate_dose": "" if match.dose is None else match.dose,
                    "candidate_name_gap": "" if match.gap is None else match.gap,
                    "bisection_name_gaps": json.dumps(match.refinements, separators=(",", ":")),
                    "achieved_norm": achieved,
                    **dict(zip(ANSWER_FIELDS, (expected[source][q], expected[target][q], clean[src][q], clean[tgt][q]),
                               strict=True)),
                    **results.get(q, dict.fromkeys(OUTCOME_FIELDS, "")),
                } for q in QUESTIONS]
                if i == 0:
                    check_first(attempt_rows, panel)
                rows.extend(attempt_rows)
            print(f"{name} {context} {source} → {target}: {sum(m.status == 'matched' for _, _, m in attempts)} verified", flush=True)
    return rows


def validate_archive(rows, source_panels):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key, index, q = prefix_key(row), int(row["root_index"]), row["question"]
        require(q in QUESTIONS and q not in grouped[key][index], f"Duplicate or unknown branch {key}, {index}, {q}")
        grouped[key][index][q] = row
    require(grouped.keys() == source_panels.keys(), "Replay and frozen prefix sets differ")
    for key, attempts in grouped.items():
        frozen = source_panels[key][MATCHED, "report"]
        reference = float(frozen["reference_name_gap"])
        grid = json.loads(frozen["grid_name_gaps"]) if frozen["grid_name_gaps"] else []
        expected = [(float(lo[0]), float(hi[0])) for lo, hi in brackets(reference, grid)]
        expected_indices = list(range(1, len(expected) + 1)) if expected else [int(frozen["match_status"] == "matched")]
        require(sorted(attempts) == expected_indices, f"Missing or additional attempts at {key}")
        check_first(attempts[expected_indices[0]].values(), source_panels[key])
        for i, attempt in sorted(attempts.items()):
            require(attempt.keys() == QUESTIONS.keys(), f"Missing branches at {key}, {i}")
            naming = attempt["report"]
            meta = ("revision", "block", "bracket_low", "bracket_high", "match_status", "match_method",
                    "reference_name_gap", "candidate_dose", "candidate_name_gap", "bisection_name_gaps", "achieved_norm")
            require(all(row[f] == naming[f] for row in attempt.values() for f in meta),
                    f"Branches use different dose metadata at {key}, {i}")
            for q, row in attempt.items():
                original = source_panels[key][MATCHED, q]
                require(all(str(row[f]) == original[f] for f in ("revision", "block", *ANSWER_FIELDS))
                        and close(row["reference_name_gap"], reference), f"Frozen branch metadata differs at {key}, {q}")
            if expected:
                low, high = expected[i - 1]
                require((float(naming["bracket_low"]), float(naming["bracket_high"])) == (low, high)
                        and low <= float(naming["candidate_dose"]) <= high, f"Mismatched bracket at {key}, {i}")
                require(naming["match_status"] in ("matched", "bisection_exhausted"),
                        f"Unknown bracket status at {key}, {i}")
            else:
                require(naming["bracket_low"] == naming["bracket_high"] == "", f"Spurious bracket at {key}, {i}")
            if naming["match_status"] == "matched":
                gap = float(naming["target_minus_strongest_other_logit"])
                require(all(row[field] != "" for row in attempt.values() for field in OUTCOME_FIELDS)
                        and designated_hit(naming) and gap > 0 and abs(gap - reference) <= MARGIN_TOLERANCE
                        and close(gap, naming["candidate_name_gap"]), f"Unverified positive naming match at {key}, {i}")
            else:
                require(all(row[field] == "" for row in attempt.values() for field in OUTCOME_FIELDS),
                        f"Unexpected measured outcome after failed attempt at {key}, {i}")
    return grouped


def summary_rows(grouped, source_panels):
    successor_rows = read_csv(ROOT / "results/matched-successors.csv")
    successor_index = {prefix_key(row): row for row in successor_rows}
    require(len(successor_index) == len(successor_rows) and successor_index.keys() == grouped.keys(),
            "Frozen successor and replay prefix sets differ")
    for key, attempts in grouped.items():
        reports = [attempts[i]["report"] for i in sorted(attempts)]
        matches = [attempts[i] for i in sorted(attempts) if attempts[i]["report"]["match_status"] == "matched"]
        first = matches[0] if matches else {}
        alternates = matches[1:]
        eligible_functions = [q for q in FUNCTIONS if clean_eligible(source_panels[key][MATCHED, q])]
        imported = source_panels[key][IMPORTED, "successor"]
        published = successor_index[key]
        earliest_disagrees = (published["plotted"] == "True"
                              and published["within_successor_rank"] == "1"
                              and published["imported_successor_rank"] != "1")
        require(earliest_disagrees == bool(matches and "successor" in eligible_functions
                                          and designated_hit(first["successor"]) and not designated_hit(imported)),
                f"Frozen successor disagreement differs at {key}")
        changed_tokens = sum(any(alt[q]["winner_id"] != first[q]["winner_id"] for q in FUNCTIONS)
                             for alt in alternates)
        changed_eligible_wins = sum(any(designated_hit(alt[q]) != designated_hit(first[q]) for q in eligible_functions)
                                    for alt in alternates)
        yield {
            **dict(zip(PREFIX, key, strict=True)),
            "prefixes": 1, "prefix_with_verified_root": int(bool(matches)),
            "prefix_with_alternative_roots": int(bool(alternates)), "attempted_brackets": sum(r["bracket_low"] != "" for r in reports),
            "verified_roots": len(matches), "alternative_verified_roots": len(alternates),
            "attempts": json.dumps([[int(r["root_index"]), r["bracket_low"], r["bracket_high"], r["match_status"]]
                                    for r in reports], separators=(",", ":")),
            "clean_eligible_functions": ",".join(eligible_functions),
            "prefix_with_alternate_function_token_change": int(bool(changed_tokens)),
            "alternate_roots_changing_any_function_token": changed_tokens,
            "prefix_with_alternate_eligible_function_win_change": int(bool(changed_eligible_wins)),
            "alternate_roots_changing_eligible_function_win": changed_eligible_wins,
            "alternate_roots_changing_function_win": sum(
                any(designated_hit(alt[q]) != designated_hit(first[q]) for q in FUNCTIONS) for alt in alternates),
            "earliest_imported_miss_within_win_on_eligible_successor": int(earliest_disagrees),
            "all_verified_roots_win_eligible_successor_on_earliest_disagreement": (
                int(all(designated_hit(a["successor"]) for a in matches)) if earliest_disagrees else ""),
            **{f"{q}_first": first[q]["winner"] if matches else "" for q in QUESTIONS},
            **{f"{q}_alternate": json.dumps([alt[q]["winner"] for alt in alternates], separators=(",", ":"))
               for q in QUESTIONS},
        }


def compare_run(reference, replay):
    def key(row):
        return (*prefix_key(row), row["root_index"], row["question"])

    index = {key(row): row for row in replay}
    require(len(index) == len(replay) == len(reference), "Repeated or missing replay rows")
    for row in reference:
        actual = index[key(row)]
        require(row.keys() == actual.keys(), f"Different replay fields for {key(row)}")
        for field, saved in row.items():
            value = actual[field]
            if field in NUMERIC and saved and value:
                same = close(saved, value)
            elif field == "bisection_name_gaps":
                left, right = json.loads(saved), json.loads(value)
                same = len(left) == len(right) and all(a[0] == b[0] and close(a[1], b[1]) for a, b in zip(left, right))
            else:
                same = value == saved
            require(same, f"Replay differs for {key(row)}, {field}: {value!r} vs {saved!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Replay on CPU with the pinned checkpoints")
    modes.add_argument("--check", action="store_true", help="Verify the archive and regenerate the summary in memory")
    modes.add_argument("--compare", type=Path, help="Compare a fresh replay with the archive")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--output", type=Path, help="Write a fresh replay CSV to a new path")
    args = parser.parse_args()
    source = panels(frozen_rows())
    if args.run:
        if args.output is None or args.output.exists():
            parser.error("--run requires a new --output path")
        rows = [r for model in MODELS for r in evaluate(model, args.scratch_dir, source)]
        validate_archive(rows, source)
        atomic_write(args.output, render(rows))
        return
    if args.output is not None:
        parser.error("--output belongs to --run")
    checksums = json.loads((ROOT / "data/checksums.json").read_bytes())
    require(file_digest(ARCHIVE) == checksums[ARCHIVE.name], "Unexpected alternative-dose archive bytes")
    rows = read_csv(ARCHIVE)
    summary = list(summary_rows(validate_archive(rows, source), source))
    require(render(summary) == SUMMARY.read_bytes(), "Stale alternative-dose summary")
    if args.compare:
        replay = read_csv(args.compare)
        validate_archive(replay, source)
        compare_run(rows, replay)
    print(f"{len(summary)} prefixes, {sum(r['verified_roots'] for r in summary)} verified roots, "
          f"{sum(r['alternative_verified_roots'] for r in summary)} alternative verified roots")


if __name__ == "__main__":
    main()
