"""Edit a common month prefix, then ask three questions using the same cached prefix."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import csv
from itertools import permutations, product
import json
from math import ceil, floor, isclose
from pathlib import Path

from month_swap.replay import CALIBRATION, capture_blocks, fit_directions
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from reader_tables import render


ROOT = Path(__file__).resolve().parents[1]
MONTHS = ("February", "April", "July", "October")
QUESTIONS = {"number": " is month number", "holiday": " has a major US holiday called",
             "successor": " is followed by"}
TARGETS = dict(zip(MONTHS, [("two", "Valentine", "March"), ("four", "Easter", "May"),
                           ("seven", "Independence", "August"), ("ten", "Halloween", "November")], strict=True))
DEMOS = (("January", "one", "New Year's Day", "February"),
         ("March", "three", "Saint Patrick's Day", "April"),
         ("November", "eleven", "Thanksgiving", "December"),
         ("December", "twelve", "Christmas", "January"))
PRIMARY_ARMS = ("source", "donor", "donor_plane", "donor_complement", "lens_one_block", "lens_band")
RANDOM_ARMS = tuple(f"random_off_plane_{seed}" for seed in range(4))
ARMS = (*PRIMARY_ARMS, "plane_at_donor_norm", "complement_at_plane_norm", *RANDOM_ARMS)


def prefix(month):
    lines = [f"The month of {m}{suffix} {answer}." for m, *answers in DEMOS
             for suffix, answer in zip(QUESTIONS.values(), answers, strict=True)]
    return "\n".join([*lines, f"The month of {month}"])


def read_targets(tokenizer):
    return {month: {q: tokenizer.encode(" " + a, add_special_tokens=False)[0]
                    for q, a in zip(QUESTIONS, answers, strict=True)} for month, answers in TARGETS.items()}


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
    block_count = len(model.model.layers)
    blocks = list(range(ceil(.38 * block_count) - 1, floor(.92 * block_count)))
    month_tokens = [tokenizer.encode(" " + month, add_special_tokens=False) for month in MONTHS]
    require(all(len(ids) == 1 for ids in month_tokens), "Month must be a single token")
    vectors = fit_directions(torch, tokenizer, model, blocks, [v[0] for v in month_tokens], CALIBRATION.read(evidence, fetch))
    expected_ids = read_targets(tokenizer)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefix_ids = {m: torch.tensor([encode(prefix(m))]) for m in MONTHS}
    suffix_ids = {q: torch.tensor([encode(s)]) for q, s in QUESTIONS.items()}
    shared_tokens = prefix_ids[MONTHS[0]][0, :-1].tolist()
    for i, m in enumerate(MONTHS):
        require(prefix_ids[m][0].tolist() == shared_tokens + month_tokens[i], "Only the month token may change")
        for q, suffix in QUESTIONS.items():
            require(encode(prefix(m) + suffix) == prefix_ids[m][0].tolist() + suffix_ids[q][0].tolist(),
                    "A tokenizer merge crossed the branch point")

    def branches(cache):
        return {q: model(input_ids=ids, cache=deepcopy(cache), use_cache=True).logits[0, -1].clone()
                for q, ids in suffix_ids.items()}

    rows = []
    with torch.inference_mode():
        states, clean = {}, {}
        for month in MONTHS:
            captured = {}
            with ExitStack() as stack:
                capture_blocks(model, blocks, captured, stack)
                base = model.model(input_ids=prefix_ids[month], use_cache=True)
            states[month] = {b: captured[b][0, -1].double().clone() for b in blocks}
            clean[month] = branches(base.cache)
            for q in QUESTIONS:
                direct = model(input_ids=torch.cat((prefix_ids[month], suffix_ids[q]), dim=1),
                               use_cache=False).logits[0, -1]
                require(torch.allclose(direct, clean[month][q], atol=4e-4, rtol=4e-5),
                        f"Prefix cache and direct clean readout disagree: {month}, {q}")
        for source, target in permutations(MONTHS, 2):
            pair = [MONTHS.index(source), MONTHS.index(target)]
            bases = {b: vectors[i, pair].T.double() for i, b in enumerate(blocks)}
            inverses = {b: torch.linalg.pinv(u) for b, u in bases.items()}
            site = blocks[0]
            u, inv = bases[site], inverses[site]
            donor = states[target][site] - states[source][site]
            plane = u @ (inv @ donor)
            complement = donor - plane
            donor_norm, plane_norm = donor.norm(), plane.norm()
            require(plane_norm > 0 and complement.norm() > 0, "Degenerate donor decomposition")
            displacements = {
                "donor": donor, "donor_plane": plane, "donor_complement": complement,
                "plane_at_donor_norm": plane * (donor_norm / plane_norm),
                "complement_at_plane_norm": complement * (plane_norm / complement.norm()),
            }
            for seed, label in enumerate(RANDOM_ARMS):
                generator = torch.Generator().manual_seed(seed)
                noise = torch.randn(donor.shape, generator=generator, dtype=donor.dtype)
                outside = noise - u @ (inv @ noise)
                displacements[label] = outside * (donor_norm / outside.norm())
            for arm in ("plane_at_donor_norm", *RANDOM_ARMS):
                require(torch.isclose(displacements[arm].norm(), donor_norm), f"Length mismatch: {arm}")
            require(torch.isclose(displacements["complement_at_plane_norm"].norm(), plane_norm),
                    "The shortened complement must match the projected donor length")
            for arm in ("donor_complement", "complement_at_plane_norm", *RANDOM_ARMS):
                require((u.T @ displacements[arm]).norm() < 1e-8 * displacements[arm].norm(),
                        f"Unexpected component along the lens directions: {arm}")
            for arm in ARMS:
                if arm == "source":
                    logits = clean[source]
                else:
                    selected = blocks if arm == "lens_band" else blocks[:1]
                    with ExitStack() as stack:
                        for b in selected:
                            def edit(_, __, output, block=b):
                                u, inv = bases[block], inverses[block]
                                h = output[0, -1].double()
                                if arm in displacements:
                                    delta = displacements[arm]
                                else:
                                    c = inv @ states[source][block]
                                    goal = c + 2 * (c.flip(0) - c)
                                    delta = u @ (goal - inv @ h)
                                updated = output.clone()
                                updated[0, -1] = (h + delta).to(output.dtype)
                                return updated
                            stack.callback(model.model.layers[b].register_forward_hook(edit).remove)
                        cache = model.model(input_ids=prefix_ids[source], use_cache=True).cache
                    logits = branches(cache)
                for q, scores in logits.items():
                    src, tgt = expected_ids[source][q], expected_ids[target][q]
                    winner = int(scores.argmax())
                    rows.append({"model": name, "revision": revision, "source": source, "target": target,
                                 "question": q, "arm": arm, "first_block": blocks[0],
                                 "last_block": blocks[-1] if arm == "lens_band" else blocks[0] if arm != "source" else "",
                                 "donor_norm": round(float(donor_norm), 6),
                                 "donor_plane_norm": round(float(plane_norm), 6),
                                 "source_answer_id": src, "target_answer_id": tgt, "winner_id": winner,
                                 "winner": tokenizer.decode([winner]), "target_rank": 1 + int((scores > scores[tgt]).sum()),
                                 "source_clean_hit": int(clean[source][q].argmax()) == src,
                                 "target_clean_hit": int(clean[target][q].argmax()) == tgt,
                                 "target_minus_source_logit": round(float(scores[tgt] - scores[src]), 6)})
        print(f"Finished all 12 ordered pairs in {name}", flush=True)
    return rows


def read_archive(root):
    path = root / "data/shared-prefix.csv"
    checksums = json.loads((root / "data/checksums.json").read_bytes())
    require(file_digest(path) == checksums[path.name], "Shared-prefix measurements differ from the release")
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def summary_rows(rows):
    expected = {(model, source, target, q, arm) for model, _, _ in MODELS.values()
                for source, target in permutations(MONTHS, 2) for q, arm in product(QUESTIONS, ARMS)}
    keys = [(r["model"], r["source"], r["target"], r["question"], r["arm"]) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected, "Incomplete or duplicate prefix conditions")
    groups = defaultdict(list)
    clean_winners = {}
    for row in rows:
        groups[row["model"], row["arm"], row["question"]].append(row)
        if row["arm"] == "source":
            key = (row["model"], row["source"], row["question"])
            winner = int(row["winner_id"])
            require(clean_winners.setdefault(key, winner) == winner, "Inconsistent clean winner")
    for (model, arm, question), panel in groups.items():
        eligible = [r for r in panel if str(r["source_clean_hit"]) == "True" and str(r["target_clean_hit"]) == "True"]
        def hits(items):
            return sum(int(r["winner_id"]) == int(r["target_answer_id"]) for r in items)
        yield {"model": model, "arm": arm, "question": question,
               "all_wins": hits(panel), "all_pairs": len(panel),
               "natural_target_matches": sum(int(r["winner_id"]) == clean_winners[model, r["target"], question]
                                             for r in panel),
               "eligible_wins": hits(eligible), "eligible_pairs": len(eligible)}


def print_summary(summary):
    for row in summary:
        print("{model} {arm} {question}: {eligible_wins}/{eligible_pairs} clean-eligible; "
              "{all_wins}/{all_pairs} all pairs".format(**row))


def compare_run(archived, replayed):
    def key(row):
        return tuple(row[k] for k in ("model", "source", "target", "arm", "question"))

    observed = {key(row): row for row in replayed}
    require(len(observed) == len(replayed) == len(archived), "Missing or duplicated replay rows")
    numeric = ("donor_norm", "donor_plane_norm", "target_minus_source_logit")
    largest = 0.0
    for ref in archived:
        case = key(ref)
        require(case in observed, f"Missing prefix condition: {case}")
        row = observed[case]
        require(row.keys() == ref.keys(), "Shared-prefix CSV columns differ")
        for field, expected in ref.items():
            if field in numeric:
                x, y = float(expected), float(row[field])
                require(isclose(x, y, abs_tol=2e-4, rel_tol=2e-5), f"{case} {field}: {x} vs {y}")
                if field == "target_minus_source_logit":
                    largest = max(largest, abs(x - y))
            else:
                require(row[field] == expected, f"{case} {field}: {expected!r} vs {row[field]!r}")
    return largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run both models on CPU and write a new CSV.")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/evidence"))
    parser.add_argument("--fetch", action="store_true", help="Fetch the pinned calibration text if missing.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path, help="Check a CPU replay CSV against the released measurements.")
    parser.add_argument("--check", action="store_true", help="Verify the summary CSV against the frozen measurements.")
    args = parser.parse_args()
    if sum(bool(flag) for flag in (args.run, args.compare, args.check)) > 1:
        parser.error("Choose one of --run, --compare or --check")
    if args.run:
        if args.output is None or args.output.exists():
            parser.error("--run requires a new --output path")
        rows = [r for short in MODELS for r in evaluate(short, args.scratch_dir, args.cache_dir, args.fetch)]
        atomic_write(args.output, render(rows))
    else:
        if args.output:
            parser.error("--output belongs to --run")
        rows = read_archive(ROOT)
        if args.compare:
            with args.compare.open(newline="") as source:
                largest = compare_run(rows, list(csv.DictReader(source)))
            print(f"Matched {len(rows)} prefix readouts. Largest absolute logit-margin difference: {largest:g}")
    summary = list(summary_rows(rows))
    if args.check:
        require(render(summary) == (ROOT / "results/shared-prefix.csv").read_bytes(), "Stale prefix summary")
    print_summary(summary)


if __name__ == "__main__":
    main()
