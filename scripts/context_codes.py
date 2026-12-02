"""Test weekday naming and arbitrary codebook lookups before and after a cached edit."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from itertools import permutations
import json
from math import ceil, isclose
from pathlib import Path

from month_swap.replay import capture_blocks
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from prefix_matching import name_gap, outcome
from prefix_transfer import ROOT, clean_eligible, designated_hit, natural_agreement, read_csv, render, row_key


DAYS = ("Monday", "Tuesday", "Thursday", "Friday")
PRE = {name: dict(zip(DAYS, colors, strict=True)) for name, colors in {
    "A": ("red", "blue", "green", "yellow"), "B": ("green", "yellow", "red", "blue"),
}.items()}
POST = {name: dict(zip(DAYS, colors, strict=True)) for name, colors in {
    "C": ("black", "white", "pink", "purple"), "D": ("pink", "purple", "black", "white"),
}.items()}
CHART = {"pre_code": "", "report": "", "post_c": "C", "post_d": "D"}
ARMS = ("no_edit", "clean_target", "within_context", "imported_context")
ARCHIVE = ROOT / "data/context-codes.csv"
SUMMARY = ROOT / "results/context-codes.csv"
NUMERIC = (
    "within_norm", "imported_norm", "applied_norm", "delta_cosine",
    "target_minus_strongest_other_logit", "source_minus_strongest_other_logit",
    "donor_pre_target_minus_strongest_other_logit", "target_minus_source_logit", "winner_minus_runner_up_logit",
)

NAME_QUESTION = "The chosen weekday is"
FIRST_QUESTION = "According to the first chart, the color code for the chosen weekday is"
SECOND_QUESTION = "According to the second chart, the color code for the chosen weekday is"
EXAMPLE_PRE = {"Wednesday": "orange", "Saturday": "brown", "Sunday": "gray"}
EXAMPLE_POST = {"Wednesday": "gray", "Saturday": "orange", "Sunday": "brown"}


def chart(book):
    return "\n".join(f"{day}: {color}" for day, color in book.items())


EXAMPLE = (
    f"Example:\nFirst chart:\n{chart(EXAMPLE_PRE)}\nChosen weekday: Saturday\n"
    f"{NAME_QUESTION} Saturday.\n{FIRST_QUESTION} brown.\n"
    f"Second chart:\n{chart(EXAMPLE_POST)}\n{SECOND_QUESTION} orange.\n\nTask:\n"
)
SUFFIXES = {
    "report": f"\n{NAME_QUESTION}",
    "pre_code": f"\n{FIRST_QUESTION}",
    **{f"post_{name.lower()}": f"\nSecond chart:\n{chart(book)}\n{SECOND_QUESTION}" for name, book in POST.items()},
}


def prefix(context, day):
    return f"{EXAMPLE}First chart:\n{chart(PRE[context])}\nChosen weekday: {day}"


def other(context):
    return "B" if context == "A" else "A"


def answer(context, day, question):
    if question == "report":
        return day
    book = POST[CHART[question]] if CHART[question] else PRE[context]
    return book[day]


def assertions_about_tokens(encode):
    """Verify identical day tokens, intact branch and answer boundaries, and equal cue positions."""
    prefixes, cues, answer_ids = {}, {}, {}
    suffixes = {question: encode(suffix) for question, suffix in SUFFIXES.items()}
    for context in PRE:
        for day in DAYS:
            cue = encode(" " + day)
            require(len(cue) == 1, f"Expected one cue token for {day}")
            cues[day] = cue[0]
            text = prefix(context, day)
            ids = encode(text)
            require(ids[-1:] == cue, f"Unexpected final cue token for {context}, {day}")
            prefixes[context, day] = ids
            for q, suffix in SUFFIXES.items():
                tokens = encode(" " + answer(context, day, q))
                require(len(tokens) == 1 and encode(text + suffix + " " + answer(context, day, q)) ==
                        ids + suffixes[q] + tokens and encode(text + suffix) == ids + suffixes[q],
                        f"Unexpected answer token or merge across cue or answer boundary: {context}, {day}, {q}")
                answer_ids[context, day, q] = tokens[0]
    for context in PRE:
        stem = prefixes[context, DAYS[0]][:-1]
        require(all(prefixes[context, day][:-1] == stem for day in DAYS), f"Changed earlier stem: {context}")
    require(len({len(ids) for ids in prefixes.values()}) == 1, "Pre codebooks changed the cue position")
    require(len(set(cues.values())) == len(DAYS), "Distinct weekdays must have distinct tokens")
    return prefixes, cues, suffixes, answer_ids


def pre_code_roles(context, source, target):
    donor = PRE[other(context)]
    recipient = PRE[context]
    return {
        "recipient_pre_source_code": recipient[source], "recipient_pre_target_code": recipient[target],
        "donor_pre_source_code": donor[source], "donor_pre_target_code": donor[target],
        "pre_context_informative": len({recipient[source], recipient[target], donor[source], donor[target]}) == 4,
    }


def evaluate(short, scratch):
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

    prefixes, cues, suffixes, expected = assertions_about_tokens(
        lambda text: tokenizer.encode(text, add_special_tokens=False))
    prefixes = {key: torch.tensor([ids]) for key, ids in prefixes.items()}
    suffixes = {question: torch.tensor([ids]) for question, ids in suffixes.items()}
    site = ceil(.38 * len(model.model.layers)) - 1
    stems = {}

    def branches(cache):
        return {q: model(input_ids=ids, cache=deepcopy(cache), use_cache=True).logits[0, -1].clone()
                for q, ids in suffixes.items()}

    def edited_branches(key, delta):
        applied = 0.

        def edit(_, __, output):
            nonlocal applied
            point = output[0, -1].double()
            updated = output.clone()
            updated[0, -1] = (point + delta).to(output.dtype)
            applied = float((updated[0, -1].double() - point).norm())
            return updated

        with ExitStack() as hooks:
            hooks.callback(model.model.layers[site].register_forward_hook(edit).remove)
            cache = model.model(input_ids=prefixes[key][:, -1:], cache=deepcopy(stems[key[0]]), use_cache=True).cache
        require(isclose(applied, float(delta.norm()), abs_tol=2e-5, rel_tol=2e-6), "Unexpected post-cast edit length")
        return applied, branches(cache)

    rows = []
    with torch.inference_mode():
        states, clean, winners = {}, {}, {}
        for context in PRE:
            stems[context] = model.model(input_ids=prefixes[context, DAYS[0]][:, :-1], use_cache=True).cache
        for key, ids in prefixes.items():
            captured = {}
            with ExitStack() as hooks:
                capture_blocks(model, [site], captured, hooks)
                cache = model.model(input_ids=ids, use_cache=True).cache
            states[key] = captured[site][0, -1].double().clone()
            clean[key] = branches(cache)
            cached = model.model(input_ids=ids[:, -1:], cache=deepcopy(stems[key[0]]), use_cache=True).cache
            for q, scores in branches(cached).items():
                direct = model(input_ids=torch.cat((ids, suffixes[q]), dim=1), use_cache=False).logits[0, -1]
                require(torch.allclose(scores, clean[key][q], atol=4e-4, rtol=4e-5)
                        and torch.allclose(scores, direct, atol=4e-4, rtol=4e-5),
                        f"Cached and direct clean branches disagree: {key}, {q}")
            winners[key] = {q: int(scores.argmax()) for q, scores in clean[key].items()}

        for context in PRE:
            donor = other(context)
            for source, target in permutations(DAYS, 2):
                src, tgt = (context, source), (context, target)
                within = states[tgt] - states[src]
                imported = states[donor, target] - states[donor, source]
                within_norm, imported_norm = float(within.norm()), float(imported.norm())
                require(within_norm > 0 and imported_norm > 0, "Degenerate weekday displacement")
                cosine = float((within @ imported) / (within_norm * imported_norm))
                code_roles = pre_code_roles(context, source, target)
                donor_code_id = expected[donor, target, "pre_code"]
                patch_results = {
                    "no_edit": (0., clean[src]), "clean_target": (0., clean[tgt]),
                    "within_context": edited_branches(src, within), "imported_context": edited_branches(src, imported),
                }
                for arm, (applied, outputs) in patch_results.items():
                    for q, scores in outputs.items():
                        ref_source, ref_target = expected[*src, q], expected[*tgt, q]
                        rows.append({
                            "model": name, "revision": revision, "context": context, "donor_context": donor,
                            "patch_context": donor if arm == "imported_context" else context if arm == "within_context" else "",
                            "source": source, "target": target, "arm": arm, "question": q, "post_context": CHART[q],
                            "block": site, "cue_position": prefixes[src].shape[1] - 1,
                            "source_cue_id": cues[source], "target_cue_id": cues[target],
                            **code_roles, "donor_pre_target_id": donor_code_id,
                            "source_answer": answer(*src, q), "target_answer": answer(*tgt, q),
                            "source_answer_id": ref_source, "target_answer_id": ref_target,
                            "source_clean_id": winners[src][q], "target_clean_id": winners[tgt][q],
                            "within_norm": within_norm, "imported_norm": imported_norm,
                            "applied_norm": applied, "delta_cosine": cosine,
                            **outcome(tokenizer, scores, ref_source, ref_target),
                            "source_rank": 1 + int((scores > scores[ref_source]).sum()),
                            "source_minus_strongest_other_logit": name_gap(scores, ref_source),
                            "donor_pre_target_rank": "" if q == "report" else 1 + int((scores > scores[donor_code_id]).sum()),
                            "donor_pre_target_minus_strongest_other_logit": "" if q == "report" else name_gap(scores, donor_code_id),
                        })
            print(f"Finished 12 weekday substitutions in {name} / {context}", flush=True)
    return rows


def archive_rows():
    checksums = json.loads((ROOT / "data/checksums.json").read_bytes())
    require(file_digest(ARCHIVE) == checksums[ARCHIVE.name], "Unexpected context-code archive bytes")
    return read_csv(ARCHIVE)


def compare_run(archived, replayed):
    observed = {row_key(r): r for r in replayed}
    require(len(observed) == len(archived) == len(replayed), "Missing or duplicate replay conditions")
    for ref in archived:
        key = row_key(ref)
        require(key in observed and observed[key].keys() == ref.keys(), f"Missing replay key or fields: {key}")
        for field, saved in ref.items():
            value = observed[key][field]
            if field in NUMERIC and saved != "" and value != "":
                equal = isclose(float(saved), float(value), abs_tol=2e-4, rel_tol=2e-5)
            else:
                equal = saved == value
            require(equal, f"{key} {field}: {value!r} vs {saved!r}")


BRANCH_SETS = {**{q: ((q,),) for q in SUFFIXES},
               "post_pooled": (("post_c",), ("post_d",)), "both_post": (("post_c", "post_d"),),
               "all_four": (tuple(SUFFIXES),)}


def donor_hit(row):
    return int(row["winner_id"]) == int(row["donor_pre_target_id"])


def check_controls(index, case, arm, question, row):
    source = index[*case, "no_edit", question]
    target = index[*case, "clean_target", question]
    fields = ("source_answer_id", "target_answer_id", "source_clean_id", "target_clean_id", "donor_pre_target_id")
    require(all(int(source[f]) == int(row[f]) for f in fields), f"Inconsistent clean references: {case}, {arm}, {question}")
    require(int(row["source_clean_id"]) == int(source["winner_id"])
            and int(row["target_clean_id"]) == int(target["winner_id"]), f"Clean control ID differs: {case}, {question}")


def summary_rows(rows):
    expected = {(model, context, source, target, arm, q) for model, _, _ in MODELS.values()
                for context in PRE for source, target in permutations(DAYS, 2) for arm in ARMS for q in SUFFIXES}
    index = {row_key(r): r for r in rows}
    require(len(rows) == len(index) == len(expected) and set(index) == expected,
            "Incomplete or duplicate weekday code conditions")
    panels = defaultdict(list)
    for model, _, _ in MODELS.values():
        for context in PRE:
            for source, target in permutations(DAYS, 2):
                case = model, context, source, target
                for arm in ARMS:
                    for q in SUFFIXES:
                        check_controls(index, case, arm, q, index[*case, arm, q])
                    for group, combinations in BRANCH_SETS.items():
                        for qs in combinations:
                            outcomes = [index[*case, arm, q] for q in qs]
                            within = [index[*case, "within_context", q] for q in qs]
                            for pair in ((model, context), ("all", "all")):
                                panels[*pair, arm, group].append((outcomes, within))

    for (model, context, arm, question), panel in panels.items():
        eligible = [(rows, within) for rows, within in panel if all(map(clean_eligible, rows))]
        first_chart = question == "pre_code"
        informative = [rows[0] for rows, _ in panel if first_chart and str(rows[0]["pre_context_informative"]) == "True"]
        informative_eligible = [r for r in informative if clean_eligible(r)]
        compare = arm == "imported_context"

        def wins(rows):
            return all(map(designated_hit, rows))

        yield {
            "model": model, "context": context, "arm": arm, "question": question,
            "trials": len(panel), "correct": sum(wins(rows) for rows, _ in panel),
            "natural_target_matches": sum(all(map(natural_agreement, rows)) for rows, _ in panel),
            "eligible_trials": len(eligible), "eligible_correct": sum(wins(rows) for rows, _ in eligible),
            "eligible_within_only": sum(wins(within) and not wins(rows) for rows, within in eligible) if compare else "",
            "eligible_imported_only": sum(wins(rows) and not wins(within) for rows, within in eligible) if compare else "",
            "eligible_both_imported_and_within": sum(wins(rows) and wins(within) for rows, within in eligible) if compare else "",
            "informative_pre_trials": len(informative) if first_chart else "",
            "uninformative_pre_trials": len(panel) - len(informative) if first_chart else "",
            "informative_pre_recipient_hits": sum(map(designated_hit, informative)) if first_chart else "",
            "informative_pre_donor_hits": sum(map(donor_hit, informative)) if first_chart else "",
            "informative_pre_eligible_trials": len(informative_eligible) if first_chart else "",
            "informative_pre_eligible_recipient_hits": sum(map(designated_hit, informative_eligible)) if first_chart else "",
            "informative_pre_eligible_donor_hits": sum(map(donor_hit, informative_eligible)) if first_chart else "",
            "eligible_mean_target_gap": (round(sum(float(r["target_minus_strongest_other_logit"]) for (r,), _ in eligible)
                                               / len(eligible), 8)
                                         if eligible and question not in ("both_post", "all_four") else ""),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run both CPU models from pinned local checkpoints.")
    mode.add_argument("--check", action="store_true", help="Verify the archive checksum and saved summary.")
    mode.add_argument("--compare", type=Path, help="Compare a CPU replay with the frozen archive.")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if args.run:
        outputs = {path.resolve() for path in (args.output, args.summary_output) if path is not None}
        if (args.output is None or any(path.exists() for path in outputs)
                or args.summary_output is not None and len(outputs) != 2):
            parser.error("--run requires new, distinct output paths")
        rows = [r for short in MODELS for r in evaluate(short, args.scratch_dir)]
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
            print(f"Matched {len(rows)} context-code readouts.")
        if args.check:
            require(render(summary) == SUMMARY.read_bytes(), "Stale context-code summary")
    for row in summary:
        print("{model} {context} {arm} {question}: {eligible_correct}/{eligible_trials} clean-eligible; "
              "{correct}/{trials} correct, {natural_target_matches}/{trials} natural target matches".format(**row))


if __name__ == "__main__":
    main()
