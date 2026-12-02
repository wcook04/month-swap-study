"""Separate weekday identity from old row positions using reordered lookup charts."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from itertools import permutations
import json
from math import ceil, isclose
from pathlib import Path

from context_codes import (
    ARMS, DAYS, EXAMPLE, NAME_QUESTION, POST, PRE, SECOND_QUESTION, archive_rows as codes_archive, chart, other,
)
from month_swap.replay import capture_blocks
from month_swap.sources import MODELS, SOURCE_HASHES, atomic_write, file_digest, require
from prefix_matching import name_gap
from prefix_transfer import ROOT, clean_eligible, designated_hit, natural_agreement, read_csv, render


EARLY_ORDERS = {
    "fixed": {"A": (0, 1, 2, 3), "B": (0, 1, 2, 3)},
    "p0": {"A": (0, 2, 1, 3), "B": (3, 1, 2, 0)},
    "p1": {"A": (3, 1, 2, 0), "B": (0, 2, 1, 3)},
}
LATE_ORDERS = {
    "fixed": (0, 1, 2, 3), "l0": (0, 1, 2, 3), "l1": (1, 0, 3, 2),
    "l2": (2, 3, 0, 1), "l3": (3, 2, 1, 0),
}
EARLY_SETTINGS = tuple(s for s in EARLY_ORDERS if s != "fixed")
LATE_SETTINGS = tuple(s for s in LATE_ORDERS if s != "fixed")
CONDITIONS = (("fixed", "fixed"), *((pre, late) for pre in EARLY_SETTINGS for late in LATE_SETTINGS))
PAIRS = tuple(permutations(DAYS, 2))
ROLES = ("target", "recipient_row", "donor_row", "source")
ARCHIVE = ROOT / "data/row-order.csv"
SUMMARY = ROOT / "results/row-order.csv"
FIELDS = ("model", "context", "source", "target", "arm", "pre_setting", "late_setting", "post_context")
NUMERIC = (
    "applied_norm", "target_margin", "source_margin", "recipient_row_margin", "donor_row_margin", "name_margin",
)


def order(setting, table):
    positions = EARLY_ORDERS[setting][table] if table in PRE else LATE_ORDERS[setting]
    return tuple(DAYS[pos] for pos in positions)


def ordered_chart(setting, table):
    book = PRE[table] if table in PRE else POST[table]
    return {day: book[day] for day in order(setting, table)}


def prefix(setting, context, day):
    return f"{EXAMPLE}First chart:\n{chart(ordered_chart(setting, context))}\nChosen weekday: {day}"


def suffix(setting, table):
    if table == "name":
        return "\n" + NAME_QUESTION
    return f"\nSecond chart:\n{chart(ordered_chart(setting, table))}\n{SECOND_QUESTION}"


def candidate_roles(pre_setting, late_setting, context, source, target, table):
    recipient, donor = order(pre_setting, context), order(pre_setting, other(context))
    late = order(late_setting, table)
    prior_row, donor_row, late_row = (seq.index(target) for seq in (recipient, donor, late))
    book = POST[table]
    colors = (book[target], book[late[prior_row]], book[late[donor_row]], book[source])
    return {
        "recipient_order": "/".join(recipient), "donor_order": "/".join(donor), "post_order": "/".join(late),
        "recipient_target_row": prior_row + 1, "donor_target_row": donor_row + 1, "post_target_row": late_row + 1,
        **{f"{role}_color": color for role, color in zip(ROLES, colors, strict=True)},
        "four_distinct": len(set(colors)) == 4,
    }


def tokenizations(encode):
    """Tokenize explicit boundaries and reject any changed cue position or color token."""
    prefixes, suffixes, tokens = {}, {}, {}
    for item in (*DAYS, *POST["C"].values()):
        ids = encode(" " + item)
        require(len(ids) == 1, f"Expected a single answer token: {item}")
        tokens[item] = ids[0]
    require(len(set(tokens.values())) == len(tokens), "Answer tokens must be distinct")
    suffixes["fixed", "name"] = encode(suffix("fixed", "name"))
    for setting in LATE_ORDERS:
        for table in POST:
            suffixes[setting, table] = encode(suffix(setting, table))
    for pre in EARLY_ORDERS:
        for context in PRE:
            stem = None
            for day in DAYS:
                text = prefix(pre, context, day)
                ids = encode(text)
                require(ids[-1] == tokens[day] and (stem is None or ids[:-1] == stem),
                        f"Unexpected cue tokens: {pre}, {context}, {day}")
                prefixes[pre, context, day] = ids
                stem = ids[:-1]
                late_options = (("fixed", "name"), *((late, table) for late in LATE_ORDERS for table in POST))
                for late, table in late_options:
                    fragment = suffix(late, table)
                    joined = ids + suffixes[late, table]
                    answer = day if table == "name" else POST[table][day]
                    require(encode(text + fragment) == joined
                            and encode(text + fragment + " " + answer) == joined + [tokens[answer]],
                            f"Merge at cue or answer boundary: {pre}, {context}, {day}, {late}, {table}")
    require(len({len(seq) for seq in prefixes.values()}) == 1, "A row permutation changed the cue position")
    require(all(len(suffixes[setting, table]) == len(suffixes["fixed", table]) for setting in LATE_ORDERS for table in POST),
            "A row permutation changed the answer position")
    return prefixes, suffixes, tokens


def row_key(row):
    return tuple(row[name] for name in FIELDS)


def token_scores(scores, token):
    return 1 + int((scores > scores[token]).sum()), name_gap(scores, token)


def name_fields(scores, target, tokenizer):
    winner = int(scores.argmax())
    rank, margin = token_scores(scores, target)
    return {"name_winner_id": winner, "name_winner": tokenizer.decode([winner]), "name_rank": rank, "name_margin": margin}


def baseline_rows():
    archive = codes_archive()
    index = {(r["model"], r["context"], r["source"], r["target"], r["arm"], r["question"]): r for r in archive}
    for row in archive:
        table = row["post_context"]
        if not table:
            continue
        key = tuple(row[k] for k in ("model", "context", "source", "target", "arm"))
        naming = index[*key, "report"]
        roles = candidate_roles("fixed", "fixed", row["context"], row["source"], row["target"], table)
        require(roles["recipient_row_color"] == roles["donor_row_color"] == row["target_answer"],
                "Original charts do not have the expected aligned rows")
        yield {
            **{field: row[field] for field in FIELDS if field not in ("pre_setting", "late_setting")},
            "pre_setting": "fixed", "late_setting": "fixed", "revision": row["revision"], "block": row["block"],
            "cue_position": row["cue_position"], "donor_context": row["donor_context"],
            **roles, "applied_norm": row["applied_norm"],
            "source_answer_id": row["source_answer_id"], "target_answer_id": row["target_answer_id"],
            "recipient_row_id": row["target_answer_id"], "donor_row_id": row["target_answer_id"],
            "source_clean_id": row["source_clean_id"], "target_clean_id": row["target_clean_id"],
            "winner_id": row["winner_id"], "winner": row["winner"],
            "target_rank": row["target_rank"], "target_margin": row["target_minus_strongest_other_logit"],
            "source_rank": row["source_rank"], "source_margin": row["source_minus_strongest_other_logit"],
            "recipient_row_rank": row["target_rank"], "recipient_row_margin": row["target_minus_strongest_other_logit"],
            "donor_row_rank": row["target_rank"], "donor_row_margin": row["target_minus_strongest_other_logit"],
            "name_target_id": naming["target_answer_id"], "name_source_id": naming["source_answer_id"],
            "name_source_clean_id": naming["source_clean_id"], "name_target_clean_id": naming["target_clean_id"],
            "name_winner_id": naming["winner_id"], "name_winner": naming["winner"], "name_rank": naming["target_rank"],
            "name_margin": naming["target_minus_strongest_other_logit"],
        }


def evaluate(short, scratch, baseline):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name, revision, weights = MODELS[short]
    directory = scratch / "models" / short
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        expected = weights if filename == "model.safetensors" else SOURCE_HASHES[f"models/{short}/{filename}"]
        require(file_digest(directory / filename) == expected, f"Unexpected checkpoint file: {filename}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").cpu().eval().requires_grad_(False)
    prefixes, suffixes, tokens = tokenizations(lambda text: tokenizer.encode(text, add_special_tokens=False))
    suffixes = {key: torch.tensor([ids]) for key, ids in suffixes.items()}
    site = ceil(.38 * len(model.model.layers)) - 1
    cue_position = len(prefixes["fixed", "A", DAYS[0]]) - 1
    refs = [r for r in baseline if r["model"] == model_name]
    require(refs and all(int(r["block"]) == site and int(r["cue_position"]) == cue_position for r in refs),
            "The row panel must preserve the released patch site and cue position")

    def branches(cache, size):
        name_key = "fixed", "name"
        result = model.model(input_ids=suffixes[name_key].expand(size, -1), cache=deepcopy(cache), use_cache=True)
        outputs = {name_key: model.lm_head(result.last_hidden_state[:, -1])}
        for table in POST:
            for start in (0, 2):
                keys = [(setting, table) for setting in LATE_SETTINGS[start:start + 2]]
                ids = torch.cat([suffixes[key] for key in keys], dim=0).repeat(size, 1)
                twin = deepcopy(cache)
                twin.batch_repeat_interleave(len(keys))
                result = model.model(input_ids=ids, cache=twin, use_cache=True)
                logits = model.lm_head(result.last_hidden_state[:, -1]).reshape(size, len(keys), -1)
                outputs.update({key: logits[:, i] for i, key in enumerate(keys)})
        return outputs

    def run_edits(context, stem_cache, states):
        keys = [(arm, source, target) for arm in ("within_context", "imported_context") for source, target in PAIRS]
        deltas = torch.stack([states[context if arm == "within_context" else other(context), target]
                              - states[context if arm == "within_context" else other(context), source]
                              for arm, source, target in keys])
        ids = torch.tensor([[tokens[source]] for _, source, _ in keys])
        cache = deepcopy(stem_cache)
        cache.batch_repeat_interleave(len(keys))
        achieved = None

        def edit(_, __, output):
            nonlocal achieved
            points = output[:, -1].double()
            updated = output.clone()
            updated[:, -1] = (points + deltas).to(output.dtype)
            achieved = (updated[:, -1].double() - points).norm(dim=-1)
            return updated

        with ExitStack() as hooks:
            hooks.callback(model.model.layers[site].register_forward_hook(edit).remove)
            cache = model.model(input_ids=ids, cache=cache, use_cache=True).cache
        require(torch.allclose(achieved, deltas.norm(dim=-1), atol=2e-5, rtol=2e-6), "Unexpected actual patch lengths")
        outputs = branches(cache, len(keys))
        return {key: (float(achieved[i]), {branch: values[i] for branch, values in outputs.items()})
                for i, key in enumerate(keys)}

    rows = []
    with torch.inference_mode():
        for pre in EARLY_SETTINGS:
            states, clean, stems = {}, {}, {}
            for context in PRE:
                ids = torch.tensor([prefixes[pre, context, day] for day in DAYS])
                stems[context] = model.model(input_ids=ids[:1, :-1], use_cache=True).cache
                captured = {}
                with ExitStack() as hooks:
                    capture_blocks(model, [site], captured, hooks)
                    full_cache = model.model(input_ids=ids, use_cache=True).cache
                full = branches(full_cache, len(DAYS))
                stem_copy = deepcopy(stems[context])
                stem_copy.batch_repeat_interleave(len(DAYS))
                cached = model.model(input_ids=ids[:, -1:], cache=stem_copy, use_cache=True).cache
                incremental = branches(cached, len(DAYS))
                for branch, last in full.items():
                    tail = suffixes[branch].expand(len(DAYS), -1)
                    direct = model.model(input_ids=torch.cat((ids, tail), dim=1), use_cache=False).last_hidden_state
                    direct = model.lm_head(direct[:, -1])
                    require(torch.allclose(last, incremental[branch], atol=4e-4, rtol=4e-5)
                            and torch.allclose(last, direct, atol=4e-4, rtol=4e-5)
                            and torch.equal(last.argmax(dim=-1), incremental[branch].argmax(dim=-1))
                            and torch.equal(last.argmax(dim=-1), direct.argmax(dim=-1)),
                            f"Cached and direct clean branches disagree: {model_name}, {pre}, {context}, {branch}")
                for i, day in enumerate(DAYS):
                    states[context, day] = captured[site][i, -1].double().clone()
                    clean[context, day] = {branch: values[i] for branch, values in full.items()}
            for context in PRE:
                edited = run_edits(context, stems[context], states)
                for source, target in PAIRS:
                    src, tgt = clean[context, source], clean[context, target]
                    runs = {"no_edit": (0., src), "clean_target": (0., tgt),
                            **{arm: edited[arm, source, target] for arm in ("within_context", "imported_context")}}
                    for arm, (norm, scores) in runs.items():
                        name_key = "fixed", "name"
                        naming = name_fields(scores[name_key], tokens[target], tokenizer)
                        for late, table in ((late, table) for late in LATE_SETTINGS for table in POST):
                            branch = late, table
                            roles = candidate_roles(pre, late, context, source, target, table)
                            ids = {role: tokens[roles[f"{role}_color"]] for role in ROLES}
                            winner = int(scores[branch].argmax())
                            candidates = {role: token_scores(scores[branch], token) for role, token in ids.items()}
                            rows.append({
                                "model": model_name, "context": context, "source": source, "target": target, "arm": arm,
                                "post_context": table, "pre_setting": pre, "late_setting": late, "revision": revision, "block": site,
                                "cue_position": cue_position, "donor_context": other(context), **roles, "applied_norm": norm,
                                "source_answer_id": ids["source"], "target_answer_id": ids["target"],
                                "recipient_row_id": ids["recipient_row"], "donor_row_id": ids["donor_row"],
                                "source_clean_id": int(src[branch].argmax()), "target_clean_id": int(tgt[branch].argmax()),
                                "winner_id": winner, "winner": tokenizer.decode([winner]),
                                **{label: value for role in ("target", "source", "recipient_row", "donor_row")
                                   for label, value in zip((f"{role}_rank", f"{role}_margin"), candidates[role], strict=True)},
                                "name_target_id": tokens[target], "name_source_id": tokens[source],
                                "name_source_clean_id": int(src[name_key].argmax()), "name_target_clean_id": int(tgt[name_key].argmax()),
                                **naming,
                            })
            print(f"Finished {pre} for both pre charts and all late orders in {model_name}", flush=True)
    return rows


def role_win(row, role):
    field = f"{role}_answer_id" if role in ("target", "source") else f"{role}_id"
    return int(row["winner_id"]) == int(row[field])


def cache_key(row):
    return tuple(row[field] for field in FIELDS if field != "late_setting")


def joint_trials(cases, minimum):
    grouped = defaultdict(list)
    for row, _, _ in cases:
        grouped[cache_key(row)].append(row)
    panels = [panel for panel in grouped.values() if len(panel) >= minimum]
    return len(panels), {
        role: sum(all(role_win(row, role) for row in panel) for panel in panels) for role in ROLES
    }


def summary_rows(rows):
    index = {row_key(r): r for r in rows}
    expected = {(model, context, source, target, arm, pre, late, table) for model, _, _ in MODELS.values()
                for context in PRE for source, target in PAIRS for arm in ARMS for pre, late in CONDITIONS for table in POST}
    require(len(rows) == len(index) == len(expected) and index.keys() == expected,
            "Incomplete or duplicate row-order measurements")
    panels = defaultdict(list)
    for row in rows:
        model, context, source, target, arm, pre, late, table = row_key(row)
        case = model, context, source, target
        source_control = index[*case, "no_edit", pre, late, table]
        target_control = index[*case, "clean_target", pre, late, table]
        require(int(row["source_clean_id"]) == int(source_control["winner_id"])
                and int(row["target_clean_id"]) == int(target_control["winner_id"]), "Inconsistent clean control labels")
        within = index[*case, "within_context", pre, late, table]
        fixed = index[*case, arm, "fixed", "fixed", table]
        panel = "fixed" if pre == "fixed" else "counterpanel"
        for group in ((model, context), (model, "all"), ("all", "all")):
            for code in (table, "all"):
                panels[*group, panel, arm, code].append((row, within, fixed))
    for (model, context, panel, arm, table), cases in panels.items():
        for stratum in ("all", "four_distinct"):
            trial = cases if stratum == "all" else [case for case in cases if str(case[0]["four_distinct"]) == "True"]
            eligible = [(r, within, fixed) for r, within, fixed in trial if clean_eligible(r)]
            fixed_eligible = [(r, fixed) for r, _, fixed in eligible if clean_eligible(fixed)]
            multi_trials, multi_wins = joint_trials(eligible, 2)
            all_trials, all_wins = joint_trials(eligible, len(LATE_SETTINGS))
            yield {
                "model": model, "context": context, "panel": panel, "arm": arm, "post_context": table, "stratum": stratum,
                "trials": len(trial), "eligible_trials": len(eligible),
                **{f"{role}_wins": sum(role_win(r, role) for r, _, _ in trial) for role in ROLES},
                **{f"eligible_{role}_wins": sum(role_win(r, role) for r, _, _ in eligible) for role in ROLES},
                "natural_target_matches": sum(natural_agreement(r) for r, _, _ in trial),
                "name_target_wins": sum(int(r["name_winner_id"]) == int(r["name_target_id"]) for r, _, _ in trial),
                "eligible_imported_only": sum(designated_hit(r) and not designated_hit(w) for r, w, _ in eligible)
                                          if arm == "imported_context" else "",
                "eligible_within_only": sum(designated_hit(w) and not designated_hit(r) for r, w, _ in eligible)
                                        if arm == "imported_context" else "",
                "eligible_both_within_and_imported": sum(designated_hit(r) and designated_hit(w) for r, w, _ in eligible)
                                                     if arm == "imported_context" else "",
                "paired_fixed_eligible_trials": len(fixed_eligible),
                "paired_fixed_eligible_current_wins": sum(designated_hit(r) for r, _ in fixed_eligible),
                "paired_fixed_eligible_fixed_wins": sum(designated_hit(f) for _, f in fixed_eligible),
                "same_cache_chart_at_least_two_clean": multi_trials,
                "same_cache_chart_at_least_two_clean_all_correct": multi_wins["target"],
                "same_cache_chart_at_least_two_clean_all_recipient_row": multi_wins["recipient_row"],
                "same_cache_chart_at_least_two_clean_all_donor_row": multi_wins["donor_row"],
                "same_cache_chart_at_least_two_clean_all_source": multi_wins["source"],
                "same_cache_chart_all_four_clean": all_trials,
                "same_cache_chart_all_four_clean_all_correct": all_wins["target"],
            }


def archive_rows():
    checksums = json.loads((ROOT / "data/checksums.json").read_bytes())
    require(file_digest(ARCHIVE) == checksums[ARCHIVE.name], "Unexpected row-order archive bytes")
    return read_csv(ARCHIVE)


def compare_run(archived, replayed):
    index = {row_key(r): r for r in replayed}
    require(len(archived) == len(index) == len(replayed), "Missing or duplicate row-order replay cells")
    for ref in archived:
        key = row_key(ref)
        require(key in index and index[key].keys() == ref.keys(), f"Missing replay condition or fields: {key}")
        for field, saved in ref.items():
            value = index[key][field]
            equal = isclose(float(value), float(saved), abs_tol=2e-4, rel_tol=2e-5) if field in NUMERIC else value == saved
            require(equal, f"{key} {field}: {value!r} vs {saved!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run both CPU checkpoints and join the archived fixed-order baseline.")
    mode.add_argument("--check", action="store_true", help="Verify the archive checksum, baseline and saved summary.")
    mode.add_argument("--compare", type=Path, help="Compare CPU measurements with the frozen archive.")
    parser.add_argument("--scratch-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if args.run:
        outputs = {path.resolve() for path in (args.output, args.summary_output) if path is not None}
        if (args.output is None or any(path.exists() for path in outputs)
                or args.summary_output is not None and len(outputs) != 2):
            parser.error("--run requires new, distinct output paths")
        baseline = list(baseline_rows())
        rows = [*baseline, *(r for short in MODELS for r in evaluate(short, args.scratch_dir, baseline))]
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
            print(f"Matched {len(rows)} row-order readouts.")
        if args.check:
            base = [r for r in rows if r["pre_setting"] == "fixed"]
            expected = [{k: str(v) for k, v in row.items()} for row in baseline_rows()]
            compare_run(expected, base)
            require(render(summary) == SUMMARY.read_bytes(), "Stale row-order summary")
    for row in summary:
        print("{model} {context} {panel} {arm} {post_context} {stratum}: {eligible_target_wins}/{eligible_trials} "
              "clean-eligible and {target_wins}/{trials} unconditional target wins".format(**row))


if __name__ == "__main__":
    main()
