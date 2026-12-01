"""Run the Anthropic month concept-swap prompts on a small CPU model."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
from itertools import permutations
import json
from math import ceil, cos, floor, radians, sin
from pathlib import Path
import re

from .sources import ARTICLE, AUTHORS, MODELS, SOURCE_HASHES
from .sources import PinnedSource, atomic_write, digest, encode, file_digest, require


MONTH_REPLAY_FILE = "anthropic_month_replay.json"
MONTH_REPLAY_ID = "anthropic-workspace-month-cpu-replay"
MODEL_STUDIES = {
    "qwen05": MONTH_REPLAY_ID,
    "smol360": "anthropic-workspace-month-cpu-replay-smol360",
}
REVISION = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
UPSTREAM = f"https://github.com/anthropics/jacobian-lens/blob/{REVISION}"
TEMPLATES = PinnedSource(
    "anthropic-flexible-generalization.json",
    f"https://raw.githubusercontent.com/anthropics/jacobian-lens/{REVISION}/data/experiments/flexible-generalization.json",
    "f48d8e877c7422e14fa60794984fde07bbd11acbda4030c0149ec0a593773fdd",
)
CALIBRATION = PinnedSource(
    "wikitext-2-pytorch-examples-test.txt",
    "https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/"
    "word_language_model/data/wikitext-2/test.txt",
    "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
)
DOSES = tuple(i / 4 for i in range(13))
FINE_BLOCK_DOSES = (0.0, *(i / 32 for i in range(24, 57)), 2.0)
BLOCK_27_GRID = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
BLOCK_28_GRID = (0.0, 0.75, 1.0, 1.125, 1.21875, 1.25, 1.375, 1.5, 1.75, 2.0)
MODEL_GRID_PENULTIMATE = (0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0)
MODEL_GRID_LAST = (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
RANDOM_CONTROL_DOSES = (0.0, 0.75, 1.25, 1.5, 1.75, 2.0, 3.0)
RANDOM_CONTROL_SEEDS = (0, 1, 2, 3)
LATE_COMPONENTS = {"source_only": (1, 0), "target_only": (0, 1), "hold_clean": (0, 0)}
COORDINATE_GRID_STRENGTHS = (0.0, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
HELD_MONTH_ANSWERS = {
    "May": ("five", "Memorial"),
    "September": ("nine", "Labor"),
    "November": ("eleven", "Thanksgiving"),
    "December": ("twelve", "Christmas"),
}
HELD_PROMPT_ORDERS = ((0, 1, 2, 3), (0, 3, 2, 1), (1, 3, 0, 2), (2, 0, 1, 3), (3, 2, 1, 0))
HELD_HOLIDAY_SOURCE = "https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/"
HELD_WORDING_MONTHS = ("November", "December")
HELD_WORDING_SETTINGS = ((1, 1), (1.25, 0.75), (2, 2), (3, 2), (2, 3))
HELD_WORDING_GRID_AXIS = (1.5, 1.75, 2, 2.25, 2.5)
HELD_WORDING_GRID_SETTINGS = tuple((alpha, beta) for alpha in HELD_WORDING_GRID_AXIS for beta in HELD_WORDING_GRID_AXIS)
HELD_WORDING_GRID_NAMES = ("original", "starting_main", "counting_major")
HELD_LAYER_BASE = (2, 2)
HELD_LAYER_ALTERNATE = (2.25, 1.75)
HELD_FINAL_BLOCK_AXIS = tuple(2 + i / 32 for i in range(9))
HELD_FINAL_SITE_BACKGROUNDS = (0, 4)
HELD_FINAL_SITES = ("omitted", "final", "month", "both")
HELD_COORDINATE_GAINS = (0.25, 0.5, 0.75, 1.0)
HELD_COORDINATE_MODES = {"common_mode": (1, 0), "contrast": (0, 1), "full": (1, 1)}
HELD_COORDINATE_ENDPOINTS = {"base": HELD_LAYER_BASE, "alternate": HELD_LAYER_ALTERNATE}
PUBLISHED_COMPONENT_GAINS = (0.5, 1.0)
PUBLISHED_NORM_WITNESSES = {
    "february-to-april": ("base", "contrast"),
    "october-to-april": ("base", "contrast"),
    "february-to-july": ("base", "common_mode"),
    "april-to-july": ("base", "common_mode"),
    "october-to-july": ("base", "common_mode"),
    "july-to-october": ("alternate", "common_mode"),
}
MONTH_NORM_DIRECTIONS = ("fitted", "in_plane_positive", "in_plane_negative", *(f"off_plane_{seed}" for seed in RANDOM_CONTROL_SEEDS))
PUBLISHED_MONTH_ANGLES = tuple(range(0, 360, 30))
PUBLISHED_ANGLE_WORDINGS = ("original", "starting_main", "counting_major")
HELD_MONTH_EXTENSIONS = ("held_month_grid", "held_month_wording", "held_month_wording_grid", "held_month_layer_subsets",
                         "held_month_final_block_sweep", "held_month_final_block_sites", "held_month_coordinate_components")
HELD_WORDING_COMPARISONS = {
    "lower_strength": ((1, 1), (1.25, 0.75)),
    "higher_strength": ((3, 2), (2, 3)),
}
HELD_QUERY_WORDINGS = {
    "starting_main": {
        "number": "Starting with January, {arg} is month number",
        "holiday": "The main holiday in {arg} is",
    },
    "counting_major": {
        "number": "Counting the months from January, {arg} is month number",
        "holiday": "The major holiday in {arg} is",
    },
    "january_one_best_known": {
        "number": "If January is one, {arg} is month number",
        "holiday": "The best-known holiday in {arg} is",
    },
    "calendar_position": {
        "number": "On a calendar starting in January, the position of {arg} is",
        "holiday": "The holiday most associated with {arg} is called",
    },
    "question_answer": {
        "number": "What number month is {arg}, if January is first? Answer:",
        "holiday": "What major holiday do Americans celebrate in {arg}? Answer:",
    },
    "labeled_completion": {
        "number": "{arg} (month number, with January as 1):",
        "holiday": "{arg} (best-known American holiday):",
    },
}
TASKS = ("number", "holiday")
ADDITIONAL_TASKS = ("season", "next_month")
FOUR_TASKS = (*TASKS, *ADDITIONAL_TASKS)
ATTRIBUTE_WHOLE_REFERENCE = "reordered_examples"
WHOLE_QUERY_POSITION = "Edit every token of the original query."
ATTRIBUTE_PREFIXES = {
    "season": "In the northern hemisphere, January is in the season of winter.\n"
              "In the northern hemisphere, November is in the season of autumn.\n"
              "In the northern hemisphere, August is in the season of summer.\n"
              "In the northern hemisphere, March is in the season of spring.\n",
    "next_month": "The month right after August is September.\n"
                  "The month right after November is December.\n"
                  "The month right after May is June.\n"
                  "The month right after December is January.\n",
}
POSITION_CONTROLS = {
    "exclude_final_token": "Edit all query tokens except the last one.",
    "only_final_token": "Edit only the last query token.",
}
LAYER_CUTOFFS = {
    "final_token_through_50pct": 0.50,
    "final_token_through_60pct": 0.60,
    "final_token_through_70pct": 0.70,
    "final_token_through_80pct": 0.80,
    "final_token_through_87_5pct": 0.875,
}
LATE_DOSE_CONDITIONS = {"late_dose_early_2": 2.0, "late_dose_early_3": 3.0}
LAST_EARLY_BLOCK = 24
WORDING_REFERENCE = "late_dose_early_2"
WORDING_STRENGTHS = (1.0, 1.25)
WORDING_TEMPLATES = {
    "late_dose_starting_main": {
        "number": "Starting with January, {arg} is month number",
        "holiday": "The main holiday in {arg} is",
    },
    "late_dose_counting_major": {
        "number": "Counting the months from January, {arg} is month number",
        "holiday": "The major holiday in {arg} is",
    },
}
NUMBER_ALIASES = {word: str(i) for i, word in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), 1,
)}
NUMBER_EXAMPLES = (
    "Counting from January, March is month number three.\n",
    "Counting from January, May is month number five.\n",
    "Counting from January, August is month number eight.\n",
    "Counting from January, November is month number eleven.\n",
)
PROMPT_PREFIXES = {
    "published": dict.fromkeys(TASKS, ""),
    "worked_examples": {
        "number": "".join(NUMBER_EXAMPLES),
        "holiday": "The biggest holiday in January is New Year's Day.\n"
                   "The biggest holiday in March is Saint Patrick's Day.\n"
                   "The biggest holiday in November is Thanksgiving.\n"
                   "The biggest holiday in December is Christmas.\n"
                   "The biggest holiday in September is Labor Day.\n",
    },
}
REORDERED_PREFIXES = {
    **PROMPT_PREFIXES["worked_examples"],
    "number": "".join(NUMBER_EXAMPLES[index] for index in (0, 1, 3, 2)),
}
PASSAGES, TOKENS, SKIP_FIRST = 32, 64, 16


def capture_blocks(model, block_ids, states, stack):
    for index in block_ids:
        def save(_, __, output, block=index):
            states[block] = output
        stack.callback(model.model.layers[index].register_forward_hook(save).remove)


def fit_directions(torch, tokenizer, model, blocks, concept_ids, calibration):
    """Take just the four requested rows of the authors' averaged Jacobian lens."""
    selected = []
    for line in calibration.decode().splitlines():
        ids = tokenizer.encode(line, add_special_tokens=False)
        if len(ids) >= TOKENS:
            selected.append(ids[:TOKENS])
            if len(selected) == PASSAGES:
                break
    require(len(selected) == PASSAGES, "Too few calibration sequences")
    rows = model.get_output_embeddings().weight[concept_ids].detach()
    totals = torch.zeros((len(blocks), len(concept_ids), rows.shape[-1]))
    for start in range(0, PASSAGES, 2):
        ids = torch.tensor(selected[start:start + 2]).repeat(len(concept_ids), 1)
        inputs = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        states = {}
        last_block = len(model.model.layers) - 1
        with ExitStack() as hooks:
            capture_blocks(model, (*blocks, last_block), states, hooks)
            model.model(inputs_embeds=inputs, use_cache=False)
        final = states[last_block].reshape(len(concept_ids), 2, TOKENS, -1)
        objective = (final[:, :, SKIP_FIRST:-1] * rows[:, None, None, :]).sum()
        grads = torch.autograd.grad(objective, tuple(states[index] for index in blocks))
        for i, grad in enumerate(grads):
            per_concept = grad.reshape(len(concept_ids), 2, TOKENS, -1)
            totals[i] += per_concept[:, :, SKIP_FIRST:-1].sum(dim=(1, 2))
        if (start + 2) % 8 == 0:
            print(f"Fit lens directions on {start + 2}/{PASSAGES} passages", flush=True)
    norms = totals.norm(dim=-1, keepdim=True)
    require(bool(torch.isfinite(norms).all() and (norms > 0).all()), "Invalid fitted directions")
    return totals / norms


def answer_hit(text, answer, task):
    text = text.strip().casefold()
    allowed = {answer.casefold()}
    if task == "number":
        allowed.add(NUMBER_ALIASES[answer])
    else:
        text = re.sub(r"^the\s+", "", text)
        if answer == "Independence" and re.match(r"(?:fourth|4th)\s+of\s+july\b", text):
            return True
        if task == "season" and answer.casefold() == "autumn":
            allowed.add("fall")
    match = re.match(r"[a-z]+|[0-9]+", text)
    return bool(match and match[0] in allowed)


def prepare_inputs(tokenizer, prompts, prefix_lengths, *, include_offsets=False):
    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False,
                      return_offsets_mapping=True)
    patch_mask = batch.offset_mapping[:, :, 1].new_tensor(prefix_lengths)[:, None] < batch.offset_mapping[:, :, 1]
    prepared = batch.input_ids, batch.attention_mask, patch_mask
    return (*prepared, batch.offset_mapping) if include_offsets else prepared


def run_logits(model, ids, mask):
    positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)
    output = model.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
    return model.lm_head(output.last_hidden_state[:, -1])


def needs_more(text, task):
    word = text.strip().casefold()
    if not word or (task == "number" and word.isdigit()):
        return True
    if task in ADDITIONAL_TASKS:
        return word == "the"
    return task == "holiday" and bool(re.fullmatch(r"the|(?:the\s+)?(?:fourth|4(?:th)?)(?:\s+of)?", word))


def probe_first_tokens(tokenizer, logits, probes):
    scores = []
    for row, probe in zip(logits, probes, strict=True):
        log_probs = row.log_softmax(-1)
        token_scores = {}
        for label, token in probe["ids"].items():
            score = row[token]
            token_scores[label] = {"logit": round(float(score), 7), "log_probability": round(float(log_probs[token]), 7),
                                   "rank": int((row > score).sum()) + 1}
        masked = row.clone()
        masked[probe["masked_ids"]] = float("-inf")
        winner = int(masked.argmax())
        scores.append({"scores": token_scores,
                       "best_without_target_month": {"id": winner, "text": tokenizer.decode([winner])}})
    return scores


def readouts(torch, model, tokenizer, ids, mask, tasks, source_answers, target_answers, *, probes=None):
    logits = run_logits(model, ids, mask)
    probabilities = logits.softmax(-1)
    top = logits.topk(5).indices
    texts = [tokenizer.decode([int(row[0])]) for row in top]
    next_ids = top[:, :1]
    prompt_length = ids.shape[1]
    for _ in range(5):
        pending = [i for i, (text, task) in enumerate(zip(texts, tasks, strict=True)) if needs_more(text, task)]
        if not pending:
            break
        ids = torch.cat((ids, next_ids), dim=-1)
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=-1)
        next_ids = run_logits(model, ids, mask).argmax(dim=-1, keepdim=True)
        for i in pending:
            texts[i] = tokenizer.decode([*ids[i, prompt_length:].tolist(), int(next_ids[i, 0])])
    rows = []
    for i, (task, source, target) in enumerate(zip(tasks, source_answers, target_answers, strict=True)):
        rows.append({
            "greedy_text": texts[i],
            "source_hit": answer_hit(texts[i], source, task),
            "target_hit": answer_hit(texts[i], target, task),
            "target_literal_first_token_hit": tokenizer.decode([int(top[i, 0])]).strip().casefold() == target.casefold(),
            "first_token_top5": [
                {"id": token, "text": tokenizer.decode([token]), "probability": round(float(probabilities[i, token]), 8)}
                for token in top[i].tolist()
            ],
        })
    if probes is not None:
        for row, probe in zip(rows, probe_first_tokens(tokenizer, logits, probes), strict=True):
            row["token_probe"] = probe
    return rows


def sweep_pair(torch, model, tokenizer, blocks, basis, pair_cases, position_control, early_strength=None, *,
               probes=None, swept_block=None, other_late_strength=0.0, strengths=DOSES, late_strengths=None,
               record_updates=None, late_component=None, late_coordinate_scales=None, late_coordinate_blocks=(),
               per_block_coordinate_scales=None, block_sites=None, coordinate_mix=None, coordinate_trace=None,
               coordinate_controls=None, norm_trace=None):
    require(record_updates is None or position_control == "only_final_token",
            "Recording activation updates requires the final-token intervention")
    task_names = [case["task"] for case in pair_cases]
    prompts = [case["prompt"] for case in pair_cases]
    ids, mask, patch_mask, offsets = prepare_inputs(tokenizer, prompts, [case["prefix_characters"] for case in pair_cases],
                                                  include_offsets=True)
    token_counts = {}
    if position_control:
        require(bool(patch_mask[:, -1].all()), "The last token must belong to the query")
        total = patch_mask.sum(dim=1).tolist()
        if position_control == "exclude_final_token":
            patch_mask[:, -1] = False
        else:
            require(position_control == "only_final_token", "Unrecognized month-swap position control")
            patch_mask[:, :-1] = False
        edited = patch_mask.sum(dim=1).tolist()
        require(all(count > 0 for count in edited), "The position control removed every edit site")
        token_counts = {task: {"query_tokens": n, "edited_tokens": k}
                        for task, n, k in zip(task_names, total, edited, strict=True)}
    site_masks = {}
    if block_sites:
        require(position_control == "only_final_token" and per_block_coordinate_scales is not None
                and block_sites.keys() <= per_block_coordinate_scales.keys(), "Unexpected token-site override")
        spans = offsets.new_tensor([case["month_span"] for case in pair_cases])
        month_mask = (offsets[:, :, 0] < spans[:, 1, None]) & (offsets[:, :, 1] > spans[:, 0, None])
        require(bool((month_mask.sum(dim=1) == 1).all()) and not bool((month_mask & patch_mask).any()),
                "Source month must occupy one token distinct from the final query token")
        for index, task in enumerate(task_names):
            for name, selected in (("month", month_mask), ("final", patch_mask)):
                token = int(ids[index][selected[index]][0])
                token_counts[task][name] = {"id": token, "text": tokenizer.decode([token]),
                                           "offset": offsets[index][selected[index]][0].tolist()}
        masks = {"omitted": patch_mask & False, "final": patch_mask, "month": month_mask, "both": patch_mask | month_mask}
        for block, site in block_sites.items():
            site_masks[block] = masks[site].repeat_interleave(len(strengths), dim=0)
    states = {}
    with ExitStack() as hooks:
        capture_blocks(model, blocks, states, hooks)
        clean_logits = run_logits(model, ids, mask)
    clean_probes = None if probes is None else dict(zip(task_names, probe_first_tokens(tokenizer, clean_logits, probes), strict=True))
    dose_count = len(strengths)
    ids, mask, patch_mask = (tensor.repeat_interleave(dose_count, dim=0) for tensor in (ids, mask, patch_mask))
    length = ids.shape[1]
    scales = torch.tensor(strengths).repeat(len(pair_cases))[:, None, None]
    overrides = {block: torch.tensor(values).repeat(len(pair_cases))[:, None, None]
                 for block, values in (late_strengths or {}).items()}
    component = None if late_component is None else torch.tensor(late_component, dtype=basis.dtype)
    if late_coordinate_scales is not None:
        require(per_block_coordinate_scales is None and bool(late_coordinate_blocks), "Conflicting coordinate schedules")
        per_block_coordinate_scales = dict.fromkeys(late_coordinate_blocks, late_coordinate_scales)
    coordinate_scales = {}
    if per_block_coordinate_scales is not None:
        require(early_strength is not None and component is None and not overrides and swept_block is None
                and bool(per_block_coordinate_scales) and per_block_coordinate_scales.keys() <= set(blocks)
                and all(len(values) == dose_count for values in per_block_coordinate_scales.values()),
                "Unexpected independent-coordinate schedule")
        coordinate_scales = {
            block: torch.tensor(values, dtype=basis.dtype).repeat(len(pair_cases), 1)[:, None, :]
            for block, values in per_block_coordinate_scales.items()
        }
    mix_block, mix_gains = None, None
    if coordinate_mix is not None:
        mix_block, gains = coordinate_mix
        require(mix_block in coordinate_scales and len(gains) == dose_count
                and position_control == "only_final_token" and not block_sites,
                "Unexpected last-block coordinate mix")
        mix_gains = torch.tensor(gains, dtype=basis.dtype).repeat(len(pair_cases), 1)[:, None, :]
    require(coordinate_controls is None or (mix_block is not None and len(coordinate_controls) == dose_count
                                             and all(name in (*MONTH_NORM_DIRECTIONS, *PUBLISHED_MONTH_ANGLES)
                                                     for name in coordinate_controls)),
            "Unexpected coordinate rotation controls")
    record_angle = coordinate_controls is not None and all(isinstance(name, int) for name in coordinate_controls)
    max_error, layer_cosines = [], []
    with ExitStack() as hooks:
        for block, atoms in zip(blocks, basis, strict=True):
            cosine = float(atoms[:, 0] @ atoms[:, 1])
            require(abs(cosine) <= 0.999, f"Month directions nearly parallel after block {block}")
            layer_cosines.append(round(cosine, 7))
            block_scales, block_mask = scales, site_masks.get(block, patch_mask)
            if early_strength is not None:
                if block in coordinate_scales:
                    block_scales = coordinate_scales[block]
                elif block in overrides:
                    block_scales = overrides[block]
                    block_mask = patch_mask & block_scales[:, :, 0].ne(0)
                elif block <= LAST_EARLY_BLOCK:
                    block_scales = early_strength
                elif swept_block is not None and block != swept_block:
                    if other_late_strength == 0:
                        continue
                    block_scales = other_late_strength
                else:
                    block_mask = patch_mask & scales[:, :, 0].ne(0)
            pinv = torch.linalg.pinv(atoms).T
            frame, control_frames, use_fitted = None, None, None
            if block == mix_block and coordinate_controls is not None:
                frame, control_frames, use_fitted = month_norm_control_frames(torch, atoms, coordinate_controls, len(pair_cases))
            clean = (states[block].to(pinv.dtype) @ pinv).repeat_interleave(dose_count, dim=0)
            exchange = clean.flip(-1) - clean
            if component is not None and block > LAST_EARLY_BLOCK:
                exchange = exchange * component
            wanted = clean + block_scales * exchange

            def clamp(_, __, output, atoms=atoms, pinv=pinv, wanted=wanted, edit_mask=block_mask[:, :, None], block=block,
                      frame=frame, control_frames=control_frames, use_fitted=use_fitted):
                prefix = output[:, :length].to(atoms.dtype)
                live = prefix @ pinv
                edit = wanted - live
                goal = wanted
                if block == mix_block:
                    common = edit.mean(dim=-1, keepdim=True)
                    edit = mix_gains[..., :1] * common + mix_gains[..., 1:] * (edit - common)
                    goal = live + edit
                delta = (edit @ atoms.T) * edit_mask
                if control_frames is not None:
                    fitted_delta = delta[:, -1, :].clone()
                    rotated = torch.bmm((fitted_delta @ frame)[:, None, :], control_frames).squeeze(1)
                    delta[:, -1, :] = torch.where(use_fitted, fitted_delta, rotated)
                    goal = live + delta @ pinv
                if record_updates is not None and block not in record_updates:
                    record_updates[block] = delta[:, -1, :].clone()
                patched = (prefix + delta).to(output.dtype)
                if norm_trace is not None and control_frames is not None and not norm_trace:
                    applied = patched[:, -1, :].to(prefix.dtype) - prefix[:, -1, :]
                    target_norm = fitted_delta.norm(dim=-1)
                    applied_norm = applied.norm(dim=-1)
                    require(bool(torch.allclose(target_norm, applied_norm, rtol=1e-5, atol=1e-5)),
                            "Applied rotation differs from the fitted update norm")
                    denom = (target_norm * applied_norm).clamp_min(1e-30)
                    norm_trace.update(fitted_norm=target_norm.tolist(), applied_norm=applied_norm.tolist(),
                                      applied_plane_norm=(applied @ frame).norm(dim=-1).tolist(),
                                      cosine=((applied * fitted_delta).sum(dim=-1) / denom).tolist())
                    if record_angle:
                        original_xy, applied_xy = fitted_delta @ frame, applied @ frame
                        determinant = original_xy[:, 0] * applied_xy[:, 1] - original_xy[:, 1] * applied_xy[:, 0]
                        norm_trace["sine"] = (determinant / denom).tolist()
                actual = patched.to(pinv.dtype) @ pinv
                if coordinate_trace is not None and block == mix_block and not coordinate_trace:
                    coordinate_trace.update(live=live[:, -1, :].tolist(), full_target=wanted[:, -1, :].tolist(),
                                            actual=actual[:, -1, :].tolist())
                error = ((actual - goal) * edit_mask).abs().max()
                max_error.append(float(error))
                return torch.cat((patched, output[:, length:]), dim=1)

            hooks.callback(model.model.layers[block].register_forward_hook(clamp).remove)
        tasks = [case["task"] for case in pair_cases for _ in strengths]
        source = [case["source_answer"] for case in pair_cases for _ in strengths]
        target = [case["target_answer"] for case in pair_cases for _ in strengths]
        dose_probes = None if probes is None else [probe for probe in probes for _ in strengths]
        rows = readouts(torch, model, tokenizer, ids, mask, tasks, source, target, probes=dose_probes)
    require(max(max_error) < 0.005, f"Clamped coordinate check failed: max error {max(max_error):.6g}")
    results = {task: rows[i * dose_count:(i + 1) * dose_count] for i, task in enumerate(task_names)}
    return results, layer_cosines, max(max_error), token_counts, clean_probes


def summarize(cases):
    summary = []
    for i, alpha in enumerate(DOSES):
        number = [case["doses"][i]["number"]["target_hit"] for case in cases]
        holiday = [case["doses"][i]["holiday"]["target_hit"] for case in cases]
        summary.append({
            "alpha": alpha, "number_hits": sum(number), "holiday_hits": sum(holiday),
            "both_hits": sum(n and h for n, h in zip(number, holiday, strict=True)),
            "number_only": [case["id"] for case, n, h in zip(cases, number, holiday, strict=True) if n and not h],
        })
    return summary


def score_transitions(doses, *, number_already_hit=False, include_zero=False):
    return [
        {"from_alpha": low["alpha"], "to_alpha": high["alpha"]}
        for i, low in enumerate(doses)
        if ((include_zero or low["alpha"] > 0)
            and low["number"]["target_hit"] == number_already_hit and low["holiday"]["target_hit"])
        for high in doses[i + 1:]
        if high["number"]["target_hit"] and not high["holiday"]["target_hit"]
    ]


def matched_holiday_losses(conditions, names):
    by_condition = {
        name: {case["id"]: {row["alpha"]: row for row in case["doses"]} for case in conditions[name]["cases"]}
        for name in names
    }
    rows = []
    for case in conditions[names[0]]["cases"]:
        transitions = case["number_gain_with_holiday_loss"] + case["number_retained_with_holiday_loss"]
        for alpha in sorted({item["to_alpha"] for item in transitions}):
            outcomes = {}
            for name in names:
                result = by_condition[name][case["id"]][alpha]
                outcomes[name] = {
                    "number_hit": result["number"]["target_hit"],
                    "holiday_hit": result["holiday"]["target_hit"],
                    "target_month_as_holiday":
                        result["holiday"]["greedy_text"].strip().casefold() == case["target"].casefold(),
                }
            rows.append({"id": case["id"], "alpha": alpha, "outcomes": outcomes})
    return rows


def position_comparison(conditions):
    """Match the position controls at the doses where the full query lost the holiday."""
    names = ("reordered_examples", *POSITION_CONTROLS)
    rows = matched_holiday_losses(conditions, names)
    return {
        "reference": "Distinct directions and strengths where the all-query run had the target number and missed the target holiday after hitting it at a lower positive strength.",
        "row_count": len(rows),
        "totals": {name: {key: sum(row["outcomes"][name][key] for row in rows)
                          for key in ("number_hit", "holiday_hit", "target_month_as_holiday")}
                   for name in names},
        "rows": rows,
    }


def layer_cutoff_comparison(conditions):
    names = ("only_final_token", *LAYER_CUTOFFS)
    rows = matched_holiday_losses(conditions, names)
    totals = {}
    for name in names:
        outcomes = [row["outcomes"][name] for row in rows]
        totals[name] = {
            "number_hit": sum(item["number_hit"] for item in outcomes),
            "holiday_hit": sum(item["holiday_hit"] for item in outcomes),
            "both_hit": sum(item["number_hit"] and item["holiday_hit"] for item in outcomes),
            "target_month_as_holiday": sum(item["target_month_as_holiday"] for item in outcomes),
        }
    return {
        "reference": "Distinct directions and strengths where the full-band final-token run hit the number and missed the holiday after hitting it at a lower positive strength.",
        "row_count": len(rows),
        "totals": totals,
        "rows": rows,
    }


def add_layer_cutoffs(study, cutoff_conditions):
    cutoff_id = "final_token_through_80pct"
    if "late_doses" in study["protocol"]:
        require(cutoff_conditions[cutoff_id] == study["conditions"][cutoff_id],
                "The archived late-dose sweeps require the same blocks 12–24 endpoint")
    conditions = {**study["conditions"], **cutoff_conditions}
    return {
        **study,
        "scope": "Twelve directed month pairs, two released function templates, three prompt formats, two position controls, five layer cutoffs, and a thirteen-strength CPU sweep.",
        "protocol": {**study["protocol"], "layer_cutoffs": "Hold the reordered prompts, final-token position, vectors, starting block, and strengths fixed. Stop the intervention after progressively later blocks. Percentages denote nominal cutoffs; the edited block indices are authoritative."},
        "conditions": conditions,
        "layer_cutoff_comparison": layer_cutoff_comparison(conditions),
    }


def replay_layer_cutoffs(torch, tokenizer, model, inputs, blocks, vectors, reference):
    final = reference["conditions"]["only_final_token"]
    prefixes = final["prompt_prefixes"]
    print("Replaying the archived final-token full-band control", flush=True)
    control = replay_condition(torch, tokenizer, model, inputs, blocks, vectors, prefixes, "only_final_token")
    require(control == {key: value for key, value in final.items() if key != "position_control"},
            "The full-band final-token replay differs from the saved reference")
    conditions = {}
    for name, fraction in LAYER_CUTOFFS.items():
        edited_blocks = [block for block in blocks if block < floor(fraction * len(model.model.layers))]
        require(edited_blocks and len(edited_blocks) < len(blocks), "Cutoff must retain a proper prefix of the band")
        print(f"Editing the final token through block {edited_blocks[-1]}", flush=True)
        conditions[name] = {
            "edited_blocks": edited_blocks,
            "nominal_cutoff_fraction": fraction,
            "position_control": POSITION_CONTROLS["only_final_token"],
            **replay_condition(torch, tokenizer, model, inputs, edited_blocks, vectors[:len(edited_blocks)],
                               prefixes, "only_final_token"),
        }
    return add_layer_cutoffs(reference, conditions)


def month_clean_readouts(torch, tokenizer, model, months, functions, prefixes, tasks):
    prompts = [prefixes[task] + functions[task]["template"].format(arg=month) for month in months for task in tasks]
    answers = [functions[task]["answers"][month] for month in months for task in tasks]
    ids, mask, _ = prepare_inputs(tokenizer, prompts, [len(prefixes[task]) for task in tasks] * len(months))
    baselines = readouts(torch, model, tokenizer, ids, mask, tasks * len(months), answers, answers)
    return {
        month: {
            task: {"prompt": prompts[len(tasks) * i + j], "expected_answer": answers[len(tasks) * i + j],
                   **baselines[len(tasks) * i + j]}
            for j, task in enumerate(tasks)
        }
        for i, month in enumerate(months)
    }


def replay_condition(torch, tokenizer, model, inputs, blocks, vectors, prefixes, position_control=None,
                     early_strength=None, tasks=TASKS):
    months = inputs["args"]
    functions = {row["name"]: row for row in inputs["funcs"]}
    with torch.inference_mode():
        clean = month_clean_readouts(torch, tokenizer, model, months, functions, prefixes, tasks)
        cases = []
        for i, j in permutations(range(len(months)), 2):
            source, target = months[i], months[j]
            specs = [
                {"task": task, "prompt": clean[source][task]["prompt"], "prefix_characters": len(prefixes[task]),
                 "source_answer": functions[task]["answers"][source], "target_answer": functions[task]["answers"][target]}
                for task in tasks
            ]
            results, cosines, error, token_counts, _ = sweep_pair(
                torch, model, tokenizer, blocks, vectors[:, [i, j]].transpose(1, 2), specs, position_control,
                early_strength,
            )
            if early_strength is None:
                for task in tasks:
                    require(results[task][0]["greedy_text"] == clean[source][task]["greedy_text"],
                            f"Zero-strength control changed {source} {task}")
            doses = [{"alpha": alpha, **{task: results[task][index] for task in tasks}}
                     for index, alpha in enumerate(DOSES)]
            case = {
                "id": f"{source.lower()}-to-{target.lower()}", "source": source, "target": target,
                "source_clean_hits": {task: clean[source][task]["source_hit"] for task in tasks},
                "target_clean_hits": {task: clean[target][task]["source_hit"] for task in tasks},
                "specs": {spec["task"]: spec for spec in specs},
                **({"position_counts": token_counts} if position_control else {}),
                "layer_basis_cosines": cosines, "max_coordinate_error": round(error, 8),
                "doses": doses,
            }
            if tasks == TASKS:
                case["number_gain_with_holiday_loss"] = score_transitions(doses, include_zero=early_strength is not None)
                case["number_retained_with_holiday_loss"] = score_transitions(
                    doses, number_already_hit=True, include_zero=early_strength is not None)
            cases.append(case)
            print(f"Measured {source} -> {target}", flush=True)
    return {"prompt_prefixes": prefixes, "clean_baselines": clean,
            **({"strength_summary": summarize(cases)} if tasks == TASKS else {}), "cases": cases}


def add_late_doses(study, late_conditions):
    if "prompt_wording" in study["protocol"] or "four_attributes" in study:
        require(late_conditions[WORDING_REFERENCE] == study["conditions"][WORDING_REFERENCE],
                "The archived extensions require the same original-prompt reference")
    return {
        **study,
        "scope": "Twelve directed month pairs, two released tasks, prompt and position controls, five layer cutoffs, and two late-block strength sweeps on CPU.",
        "protocol": {**study["protocol"], "late_doses": "Hold the strength on blocks 12–24 fixed. Sweep the strength on blocks 25–28 independently, with zero leaving those blocks unedited."},
        "conditions": {**study["conditions"], **late_conditions},
    }


def replay_late_doses(torch, tokenizer, model, inputs, blocks, vectors, reference):
    archived = reference["conditions"]
    full, cutoff = (archived[name] for name in ("only_final_token", "final_token_through_80pct"))
    require(cutoff["edited_blocks"][-1] == LAST_EARLY_BLOCK, "The saved cutoff has the wrong last early block")
    conditions = {}
    for name, alpha in LATE_DOSE_CONDITIONS.items():
        print(f"Varying blocks 25–28 with blocks 12–24 fixed at strength {alpha}", flush=True)
        result = replay_condition(torch, tokenizer, model, inputs, blocks, vectors, full["prompt_prefixes"],
                                  "only_final_token", early_strength=alpha)
        uniform_index = DOSES.index(alpha)
        for case, all_blocks, earlier in zip(result["cases"], full["cases"], cutoff["cases"], strict=True):
            require(case["id"] == all_blocks["id"] == earlier["id"], "Late-dose reference cases differ")
            for task in TASKS:
                require(case["doses"][0][task] == earlier["doses"][uniform_index][task],
                        f"Late-off control differs for {case['id']} {task}")
                require(case["doses"][uniform_index][task] == all_blocks["doses"][uniform_index][task],
                        f"Uniform-strength control differs for {case['id']} {task}")
        conditions[name] = {
            "position_control": POSITION_CONTROLS["only_final_token"],
            "strength_schedule": {"axis": "late_strength", "early_strength": alpha,
                                  "early_blocks": [block for block in blocks if block <= LAST_EARLY_BLOCK],
                                  "late_blocks": [block for block in blocks if block > LAST_EARLY_BLOCK],
                                  "late_off_control": "final_token_through_80pct",
                                  "uniform_control": "only_final_token"},
            **result,
        }
    return add_late_doses(reference, conditions)


def reword_prompts(inputs, prefixes, templates):
    functions, rewritten = [], {}
    for function in inputs["funcs"]:
        task = function["name"]
        if task not in templates:
            functions.append(function)
            continue
        before, after = function["template"].split("{arg}")
        stem = re.compile(f"{re.escape(before)}([A-Z][a-z]+){re.escape(after)}")
        lines = prefixes[task].splitlines(keepends=True)
        for line in lines:
            require(stem.match(line) is not None, f"Unexpected worked example for {task}")
        rewritten[task] = "".join(stem.sub(lambda match: templates[task].format(arg=match[1]), line, count=1)
                                  for line in lines)
        functions.append({**function, "template": templates[task]})
    return {**inputs, "funcs": functions}, rewritten


def add_prompt_wording(study, wording_conditions):
    return {
        **study,
        "scope": "Twelve directed month pairs, two released tasks, prompt and position controls, five layer cutoffs, late-block dose sweeps, and two new prompt wordings on CPU.",
        "protocol": {**study["protocol"],
                     "prompt_wording": "Apply the original late-strength schedule using two fixed paraphrases. The worked examples use the same wording as the query. No answer labels or example months change."},
        "conditions": {**study["conditions"], **wording_conditions},
    }


def replay_prompt_wording(torch, tokenizer, model, inputs, blocks, vectors, reference):
    archived = reference["conditions"][WORDING_REFERENCE]
    schedule = archived["strength_schedule"]
    conditions = {}
    for name, templates in WORDING_TEMPLATES.items():
        variant, prefixes = reword_prompts(inputs, archived["prompt_prefixes"], templates)
        print(f"Scoring new prompt wording: {name}", flush=True)
        result = replay_condition(torch, tokenizer, model, variant, blocks, vectors, prefixes,
                                  "only_final_token", early_strength=schedule["early_strength"])
        conditions[name] = {
            "position_control": POSITION_CONTROLS["only_final_token"],
            "strength_schedule": {key: value for key, value in schedule.items()
                                  if key not in ("late_off_control", "uniform_control")},
            "prompt_variant": {"templates": templates, "reference_condition": WORDING_REFERENCE},
            **result,
        }
    return add_prompt_wording(reference, conditions)


def add_four_attributes(study, attributes):
    for name, result in ((WORDING_REFERENCE, attributes), (ATTRIBUTE_WHOLE_REFERENCE, attributes["whole_query_control"])):
        archived = study["conditions"][name]
        require(result["reference_condition"] == name and result["reference_sha256"] == digest(encode(archived)),
                f"The archived four-attribute sweep requires the same number and holiday reference: {name}")
    return {
        **study,
        "scope": "Twelve directed month pairs and all four published month functions, with prompt, position, layer and strength controls on CPU.",
        "protocol": {**study["protocol"],
                     "four_attributes": "Replay season and next month on the original-prompt late-strength schedule and with the whole query edited at uniform strength. Each new function uses four worked examples outside the evaluation months, ordered by choosing the first permutation with four clean hits. Score the first greedy answer word, accepting fall for autumn."},
        "four_attributes": attributes,
    }


def replay_four_attributes(torch, tokenizer, model, inputs, blocks, vectors, reference):
    sweeps = {}
    for name, position in ((WORDING_REFERENCE, "only_final_token"), (ATTRIBUTE_WHOLE_REFERENCE, None)):
        archived = reference["conditions"][name]
        schedule = archived.get("strength_schedule", {"axis": "uniform_strength"})
        print(f"Measuring season and next month against {name}", flush=True)
        result = replay_condition(torch, tokenizer, model, inputs, blocks, vectors, ATTRIBUTE_PREFIXES,
                                  position, early_strength=schedule.get("early_strength"), tasks=ADDITIONAL_TASKS)
        for new_case, old_case in zip(result["cases"], archived["cases"], strict=True):
            require(new_case["id"] == old_case["id"] and new_case["layer_basis_cosines"] == old_case["layer_basis_cosines"],
                    "Four-attribute replay differs from the archived case order or direction geometry")
        sweeps[name] = {
            "reference_condition": name,
            "reference_sha256": digest(encode(archived)),
            "position_control": archived.get("position_control", WHOLE_QUERY_POSITION),
            "strength_schedule": {key: value for key, value in schedule.items()
                                  if key not in ("late_off_control", "uniform_control")},
            **result,
        }
    return add_four_attributes(reference, {
        **sweeps[WORDING_REFERENCE],
        "tasks": list(FOUR_TASKS),
        "additional_tasks": list(ADDITIONAL_TASKS),
        "templates": {row["name"]: row["template"] for row in inputs["funcs"] if row["name"] in ADDITIONAL_TASKS},
        "whole_query_control": sweeps[ATTRIBUTE_WHOLE_REFERENCE],
    })


def add_token_probes(study, probes):
    require(probes.keys() == LATE_DOSE_CONDITIONS.keys(), "Unexpected token-probe conditions")
    for name, probe in probes.items():
        require(probe["reference_sha256"] == digest(encode(study["conditions"][name])),
                f"Token probes require the archived strength sweep: {name}")
    return {
        **study,
        "protocol": {**study["protocol"], "token_probes": (
            "Record full-vocabulary ranks, logits and log probabilities of the leading-space literal answers and month-name tokens. "
            "Also record the first-token winner after masking single-token title, lower and upper-case spellings of the target month, with and without leading space. "
            "Masking changes the readout alone."
        )},
        "token_probes": probes,
    }


def month_probe_spec(tokenizer, source_month, target_month, spec):
    strings = {"source_answer": spec["source_answer"], "target_answer": spec["target_answer"],
               "source_month": source_month, "target_month": target_month}
    ids = {}
    for name, text in strings.items():
        tokens = tokenizer.encode(f" {text}", add_special_tokens=False)
        require(len(tokens) == 1, f"Readout needs a literal single token for {text}")
        ids[name] = tokens[0]
    masked_ids = set()
    for spelling in (target_month, target_month.lower(), target_month.upper()):
        for prefix in ("", " "):
            tokens = tokenizer.encode(prefix + spelling, add_special_tokens=False)
            if len(tokens) == 1:
                masked_ids.add(tokens[0])
    require(ids["target_month"] in masked_ids and ids["target_answer"] not in masked_ids,
            "Target-month mask overlaps the literal answer")
    return {"ids": ids, "masked_ids": sorted(masked_ids)}


def replay_token_probes(torch, tokenizer, model, inputs, blocks, vectors, reference):
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    sweeps = {}
    with torch.inference_mode():
        for name, early in LATE_DOSE_CONDITIONS.items():
            archived = reference["conditions"][name]
            print(f"Probing first-token scores for {name}", flush=True)
            cases = []
            for case in archived["cases"]:
                specs = [case["specs"][task] for task in TASKS]
                source, target = case["source"], case["target"]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
                results, cosines, _, _, clean = sweep_pair(torch, model, tokenizer, blocks, basis, specs, "only_final_token",
                                                           early_strength=early, probes=probes)
                require(cosines == case["layer_basis_cosines"], f"Direction geometry differs for {name}/{case['id']}")
                points = []
                for i, alpha in enumerate(DOSES):
                    archived_point = case["doses"][i]
                    require(archived_point["alpha"] == alpha, f"Strength differs for {name}/{case['id']}")
                    point = {"alpha": alpha}
                    for task in TASKS:
                        row = results[task][i]
                        probe = row.pop("token_probe")
                        require(row == archived_point[task], f"Replay readout differs for {name}/{case['id']}/{task}/{alpha}")
                        point[task] = probe
                    points.append(point)
                cases.append({"id": case["id"], "tokens": dict(zip(TASKS, probes, strict=True)),
                              "clean_source": clean, "points": points})
                print(f"Probed {source} -> {target}", flush=True)
            sweeps[name] = {"reference_sha256": digest(encode(archived)), "cases": cases}
    return add_token_probes(reference, sweeps)


def add_block_sweeps(study, sweeps):
    require(sweeps["reference_sha256"] == digest(encode(study["conditions"][WORDING_REFERENCE])),
            "Block sweeps require the same archived early-2 reference")
    return {
        **study,
        "protocol": {**study["protocol"], "block_sweeps": (
            "Hold blocks 12–24 at 2 and edit the final query token. Sweep one late block from 0 to 3. "
            "Run each sweep with the other late blocks off and with them held at 2. "
            "Zero leaves the selected block unedited."
        )},
        "block_sweeps": sweeps,
    }


def block_readout(row, scores):
    return {
        "greedy_text": row["greedy_text"], "target_hit": row["target_hit"],
        "target_answer_rank": scores["target_answer"]["rank"],
        "target_month_rank": scores["target_month"]["rank"],
        "month_minus_answer_logit": round(scores["target_month"]["logit"] - scores["target_answer"]["logit"], 6),
    }


def same_block_readout(current, saved):
    return (all(current[key] == saved[key] for key in current if key != "month_minus_answer_logit")
            and abs(current["month_minus_answer_logit"] - saved["month_minus_answer_logit"]) < 0.0002)


def replay_block_sweeps(torch, tokenizer, model, inputs, blocks, vectors, reference):
    archived = reference["conditions"][WORDING_REFERENCE]
    schedule = archived["strength_schedule"]
    early = schedule["early_strength"]
    early_blocks = schedule["early_blocks"]
    late_blocks = schedule["late_blocks"]
    require(early == 2 and blocks == early_blocks + late_blocks and early_blocks[-1] == LAST_EARLY_BLOCK,
            "Unexpected block schedule for the single-block sweeps")
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    sweeps = []
    with torch.inference_mode():
        for other_strength in (0.0, early):
            for block in late_blocks:
                print(f"Sweeping block {block}, other late blocks at {other_strength:g}", flush=True)
                cases = []
                for case in archived["cases"]:
                    source, target = case["source"], case["target"]
                    specs = [case["specs"][task] for task in TASKS]
                    probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                    basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
                    results, cosines, error, _, _ = sweep_pair(
                        torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=early,
                        probes=probes, swept_block=block, other_late_strength=other_strength,
                    )
                    require(cosines == case["layer_basis_cosines"], f"Direction geometry differs for {case['id']}")
                    points = []
                    for i, alpha in enumerate(DOSES):
                        point = {"alpha": alpha}
                        for task in TASKS:
                            row = results[task][i]
                            scores = row.pop("token_probe")["scores"]
                            if alpha == other_strength:
                                require(row == case["doses"][i][task],
                                        f"Block {block} endpoint differs for {case['id']}/{task}/{alpha}")
                            point[task] = block_readout(row, scores)
                        points.append(point)
                    cases.append({"id": case["id"], "max_coordinate_error": round(error, 8), "points": points})
                sweeps.append({"block": block, "other_late_strength": other_strength, "cases": cases})
    return add_block_sweeps(reference, {
        "reference_condition": WORDING_REFERENCE, "reference_sha256": digest(encode(archived)),
        "early_strength": early, "early_blocks": early_blocks, "late_blocks": late_blocks, "sweeps": sweeps,
    })


def add_fine_block_sweeps(study, data):
    require(data["coarse_sha256"] == digest(encode(study["block_sweeps"])),
            "The finer block sweeps require the same coarse block controls")
    require(data["wordings"].keys() == {WORDING_REFERENCE, *WORDING_TEMPLATES}, "Unexpected fine-sweep wordings")
    for name, wording in data["wordings"].items():
        require(wording["reference_sha256"] == digest(encode(study["conditions"][name])),
                f"The fine block sweep requires the same prompt reference: {name}")
    return {
        **study,
        "protocol": {**study["protocol"], "fine_block_sweeps": (
            "Hold blocks 12–27 at strength 2 and sweep block 28 on the final query token. "
            "Measure 0.75–1.75 in 1/32 steps, with separate off and uniform-2 controls. "
            "Use the three already archived wording conditions."
        )},
        "fine_block_sweeps": data,
    }


def replay_fine_block_sweeps(torch, tokenizer, model, inputs, blocks, vectors, reference):
    coarse = reference["block_sweeps"]
    block, other = coarse["late_blocks"][-1], coarse["early_strength"]
    require(block == 28 and other == 2 and blocks == coarse["early_blocks"] + coarse["late_blocks"],
            "Unexpected block schedule for the fine replay")
    coarse_run = next(s for s in coarse["sweeps"] if s["block"] == block and s["other_late_strength"] == other)
    coarse_points = {case["id"]: {row["alpha"]: row for row in case["points"]} for case in coarse_run["cases"]}
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    wordings = {}
    with torch.inference_mode():
        for name in (WORDING_REFERENCE, *WORDING_TEMPLATES):
            archived = reference["conditions"][name]
            print(f"Measuring fine block {block} sweep for {name}", flush=True)
            cases = []
            for case in archived["cases"]:
                source, target = case["source"], case["target"]
                specs = [case["specs"][task] for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
                results, cosines, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=other,
                    probes=probes, swept_block=block, other_late_strength=other, strengths=FINE_BLOCK_DOSES,
                )
                require(cosines == case["layer_basis_cosines"], f"Direction geometry differs for {case['id']}")
                points = []
                for i, alpha in enumerate(FINE_BLOCK_DOSES):
                    point = {"alpha": alpha}
                    for task in TASKS:
                        row = results[task][i]
                        point[task] = block_readout(row, row["token_probe"]["scores"])
                        if alpha == other:
                            saved = case["doses"][DOSES.index(other)][task]
                            require(all(row[key] == saved[key] for key in ("greedy_text", "target_hit", "source_hit"))
                                    and row["first_token_top5"][0]["id"] == saved["first_token_top5"][0]["id"],
                                    f"Uniform endpoint differs for {name}/{case['id']}/{task}")
                        if name == WORDING_REFERENCE and alpha in coarse_points[case["id"]]:
                            fine, saved = point[task], coarse_points[case["id"]][alpha][task]
                            require(same_block_readout(fine, saved),
                                    f"Coarse replay differs for {case['id']}/{task}/{alpha}")
                    points.append(point)
                cases.append({"id": case["id"], "max_coordinate_error": round(error, 8), "points": points})
            wordings[name] = {"reference_sha256": digest(encode(archived)), "cases": cases}
    return add_fine_block_sweeps(reference, {
        "coarse_sha256": digest(encode(coarse)), "swept_block": block, "fixed_strength": other,
        "strengths": list(FINE_BLOCK_DOSES), "fine_step": 1 / 32, "wordings": wordings,
    })


def add_block_grid(study, grid):
    require(grid["fine_sha256"] == digest(encode(study["fine_block_sweeps"])),
            "The two-block grid requires the same fine block 28 controls")
    for name, wording in grid["wordings"].items():
        require(wording["reference_sha256"] == digest(encode(study["conditions"][name])),
                f"The two-block grid requires the same prompt reference: {name}")
    return {
        **study,
        "protocol": {**study["protocol"], "block_grid": (
            "Sweep blocks 27 and 28 independently on the final query token. Hold blocks 12–26 at 2. "
            "Zero leaves the corresponding block unedited. Measure all 12 directions in the original wording "
            "and retest the three original uniform-strength-2 number-only directions in the two paraphrases."
        )},
        "block_grid": grid,
    }


def replay_block_grid(torch, tokenizer, model, inputs, blocks, vectors, reference):
    fine = reference["fine_block_sweeps"]
    coarse = reference["block_sweeps"]
    require(fine["swept_block"] == 28 and fine["fixed_strength"] == 2 and blocks == list(range(12, 29)),
            "Unexpected schedule for the two-block grid")
    original_cases = reference["conditions"][WORDING_REFERENCE]["cases"]
    uniform_index = DOSES.index(2)
    focus = [case["id"] for case in original_cases if case["doses"][uniform_index]["number"]["target_hit"]
             and not case["doses"][uniform_index]["holiday"]["target_hit"]]
    old_27 = next(s for s in coarse["sweeps"] if s["block"] == 27 and s["other_late_strength"] == 2)
    control_27 = {case["id"]: {row["alpha"]: row for row in case["points"]} for case in old_27["cases"]}
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    wordings = {}
    with torch.inference_mode():
        for name in (WORDING_REFERENCE, *WORDING_TEMPLATES):
            print(f"Measuring blocks 27 and 28 for {name}", flush=True)
            archived = reference["conditions"][name]
            control_28 = {case["id"]: {row["alpha"]: row for row in case["points"]}
                          for case in fine["wordings"][name]["cases"]}
            cases = []
            selected = [case for case in archived["cases"] if name == WORDING_REFERENCE or case["id"] in focus]
            for case in selected:
                case_id, source, target = (case[key] for key in ("id", "source", "target"))
                specs = [case["specs"][task] for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
                rows, max_errors = [], []
                for start in range(0, len(BLOCK_27_GRID), 3):
                    block_27 = BLOCK_27_GRID[start:start + 3]
                    results, cosines, error, _, _ = sweep_pair(
                        torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2,
                        probes=probes, swept_block=28, other_late_strength=2,
                        strengths=BLOCK_28_GRID * len(block_27),
                        late_strengths={27: [alpha for alpha in block_27 for _ in BLOCK_28_GRID]},
                    )
                    require(cosines == case["layer_basis_cosines"], f"Grid direction geometry differs for {case_id}")
                    max_errors.append(error)
                    for i, alpha_27 in enumerate(block_27):
                        cells = []
                        for j, alpha_28 in enumerate(BLOCK_28_GRID):
                            cell = {"alpha": alpha_28}
                            for task in TASKS:
                                row = results[task][i * len(BLOCK_28_GRID) + j]
                                point = block_readout(row, row["token_probe"]["scores"])
                                if alpha_27 == 2:
                                    require(same_block_readout(point, control_28[case_id][alpha_28][task]),
                                            f"Block 28 control differs for {name}/{case_id}/{task}/{alpha_28}")
                                if name == WORDING_REFERENCE and alpha_28 == 2:
                                    require(same_block_readout(point, control_27[case_id][alpha_27][task]),
                                            f"Block 27 control differs for {case_id}/{task}/{alpha_27}")
                                cell[task] = point
                            cells.append(cell)
                        rows.append({"strength_27": alpha_27, "cells": cells})
                cases.append({"id": case_id, "max_coordinate_error": round(max(max_errors), 8), "rows": rows})
            wordings[name] = {"reference_sha256": digest(encode(archived)), "cases": cases}
    return add_block_grid(reference, {
        "fine_sha256": digest(encode(fine)), "focus_cases": focus, "fixed_strength": 2,
        "fixed_blocks": list(range(12, 27)), "strengths_27": list(BLOCK_27_GRID), "strengths_28": list(BLOCK_28_GRID),
        "wordings": wordings,
    })


def add_model_grid(study, grid):
    require(study["blocks"] == grid["fixed_blocks"] + grid["swept_blocks"] and study["revision"] == grid["revision"],
            "The cross-model grid requires the same Qwen checkpoint and layer band")
    return {
        **study,
        "protocol": {**study["protocol"], "model_grid": (
            "Measure Qwen on the exact original-wording SmolLM2 prompts, using the same two axes on the last "
            "two blocks of the edited band for each model. Fit the directions separately on each model. "
            "Use float64 for the projection and write back float32. Measure both positions at uniform strength 2."
        )},
        "model_grid": grid,
    }


def replay_model_grid(torch, tokenizer, model, inputs, blocks, vectors, reference):
    months = inputs["args"]
    functions = {row["name"]: row for row in inputs["funcs"]}
    penultimate, last = blocks[-2:]
    require((penultimate, last) == (20, 21), "Qwen edited band changed")
    cases = []
    with torch.inference_mode():
        clean = month_clean_readouts(torch, tokenizer, model, months, functions, REORDERED_PREFIXES, TASKS)
        for i, j in permutations(range(len(months)), 2):
            source, target = months[i], months[j]
            specs = [
                {"task": task, "prompt": clean[source][task]["prompt"], "prefix_characters": len(REORDERED_PREFIXES[task]),
                 "source_answer": clean[source][task]["expected_answer"], "target_answer": clean[target][task]["expected_answer"]}
                for task in TASKS
            ]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            basis = vectors[:, [i, j]].transpose(1, 2)
            rows, errors = [], []
            for start in range(0, len(MODEL_GRID_PENULTIMATE), 3):
                penultimate_strengths = MODEL_GRID_PENULTIMATE[start:start + 3]
                last_strengths = MODEL_GRID_LAST * len(penultimate_strengths)
                results, _, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes,
                    strengths=last_strengths,
                    late_strengths={penultimate: [alpha for alpha in penultimate_strengths for _ in MODEL_GRID_LAST],
                                    last: last_strengths},
                )
                errors.append(error)
                for k, alpha in enumerate(penultimate_strengths):
                    cells = []
                    for l, beta in enumerate(MODEL_GRID_LAST):
                        point = {"alpha": beta}
                        for task in TASKS:
                            row = results[task][k * len(MODEL_GRID_LAST) + l]
                            point[task] = block_readout(row, row["token_probe"]["scores"])
                        cells.append(point)
                    rows.append({"penultimate_strength": alpha, "cells": cells})
            whole, _, error, _, _ = sweep_pair(
                torch, model, tokenizer, blocks, basis, specs, None, probes=probes, strengths=(2.0,),
            )
            errors.append(error)
            cases.append({
                "id": f"{source.lower()}-to-{target.lower()}", "source": source, "target": target,
                "max_coordinate_error": round(max(errors), 8), "rows": rows,
                "whole_query_uniform_2": {"alpha": 2.0, **{task: block_readout(whole[task][0], whole[task][0]["token_probe"]["scores"])
                                                         for task in TASKS}},
            })
            print(f"Measured Qwen {source} -> {target}", flush=True)
    return add_model_grid(reference, {
        "revision": reference["revision"], "fixed_blocks": blocks[:-2], "swept_blocks": [penultimate, last],
        "fixed_strength": 2.0, "penultimate_strengths": list(MODEL_GRID_PENULTIMATE), "last_strengths": list(MODEL_GRID_LAST),
        "prompt_prefixes": REORDERED_PREFIXES, "clean_baselines": clean, "cases": cases,
    })


def orthogonal_month_frame(torch, atoms, fitted_frame, generator):
    draw = torch.randn(atoms.shape, generator=generator, dtype=atoms.dtype)
    orthogonal = draw - fitted_frame @ (fitted_frame.T @ draw)
    return torch.linalg.qr(orthogonal).Q


def month_norm_control_frames(torch, atoms, controls, task_count):
    frame = torch.linalg.qr(atoms).Q
    right_angle = frame.new_tensor(((0, 1), (-1, 0)))
    perpendicular = right_angle @ frame.T
    frames = {"fitted": frame.T, "in_plane_positive": perpendicular, "in_plane_negative": -perpendicular}
    for name in dict.fromkeys(controls):
        if isinstance(name, int):
            angle = radians(name)
            frames[name] = cos(angle) * frame.T + sin(angle) * perpendicular
        elif name.startswith("off_plane_"):
            seed = int(name.rsplit("_", 1)[1])
            rotated = orthogonal_month_frame(torch, atoms, frame, torch.Generator().manual_seed(seed))
            require(float((rotated.T @ frame).abs().max()) < 1e-8, "Random control overlaps the fitted directions")
            frames[name] = rotated.T
    return (frame, torch.stack([frames[name] for name in controls]).repeat(task_count, 1, 1),
            torch.tensor([name in ("fitted", 0) for name in controls]).repeat(task_count)[:, None])


def rotated_month_updates(torch, updates, basis):
    generators = [torch.Generator().manual_seed(seed) for seed in RANDOM_CONTROL_SEEDS]
    rotations, alignment = {}, []
    for (block, delta), atoms in zip(updates.items(), basis, strict=True):
        fitted_frame = torch.linalg.qr(atoms).Q
        coordinates = delta @ fitted_frame
        rotated = []
        for generator in generators:
            random_frame = orthogonal_month_frame(torch, atoms, fitted_frame, generator)
            alignment.append(float((random_frame.T @ fitted_frame).abs().max()))
            rotated.append(coordinates @ random_frame.T)
        rotations[block] = torch.cat(rotated)
    require(max(alignment) < 1e-8, "Random control frame overlaps the fitted directions")
    return rotations, max(alignment)


def read_rotated_month_controls(torch, model, tokenizer, specs, probes, updates, basis):
    prompts = [spec["prompt"] for spec in specs]
    ids, mask, _ = prepare_inputs(tokenizer, prompts, [spec["prefix_characters"] for spec in specs])
    position = ids.shape[1] - 1
    dose_count, seed_count = len(RANDOM_CONTROL_DOSES), len(RANDOM_CONTROL_SEEDS)
    ids, mask = (t.repeat_interleave(dose_count, dim=0).repeat(seed_count, 1) for t in (ids, mask))
    rotations, alignment = rotated_month_updates(torch, updates, basis)
    errors = []
    with ExitStack() as hooks:
        for block, rotated in rotations.items():
            wanted_norm = updates[block].norm(dim=-1).repeat(seed_count)

            def apply_update(_, __, output, rotated=rotated, wanted_norm=wanted_norm):
                old = output[:, position].to(rotated.dtype)
                new = (old + rotated).to(output.dtype)
                drift = ((new.to(rotated.dtype) - old).norm(dim=-1) - wanted_norm).abs()
                errors.append(drift.reshape(seed_count, -1).amax(dim=1))
                return torch.cat((output[:, :position], new[:, None], output[:, position + 1:]), dim=1)

            hooks.callback(model.model.layers[block].register_forward_hook(apply_update).remove)
        tasks, source, target = ([spec[key] for spec in specs for _ in RANDOM_CONTROL_DOSES] * seed_count
                                 for key in ("task", "source_answer", "target_answer"))
        repeated_probes = [spec for spec in probes for _ in RANDOM_CONTROL_DOSES] * seed_count
        rows = readouts(torch, model, tokenizer, ids, mask, tasks, source, target, probes=repeated_probes)
    max_errors = torch.stack(errors).amax(dim=0).tolist()
    require(max(max_errors) < 0.0002, "Random control update magnitudes differ after model precision cast")
    return rows, max_errors, alignment


def add_random_control(study, data):
    require(data["reference_sha256"] == digest(encode(study["conditions"][WORDING_REFERENCE])),
            "Random controls require the same fitted intervention reference")
    return {
        **study,
        "protocol": {**study["protocol"], "random_control": (
            "Replay the original final-token early-2 intervention at seven strengths and record its actual computed update vectors. "
            "At each block rotate the recorded two-dimensional update into a seeded random plane orthogonal to the fitted plane. "
            "Replay the same per-prompt, per-block update lengths on the random trajectory without recalculating them from its activations."
        )},
        "random_control": data,
    }


def replay_random_control(torch, tokenizer, model, inputs, blocks, vectors, reference):
    archived = reference["conditions"][WORDING_REFERENCE]
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    dose_count = len(RANDOM_CONTROL_DOSES)
    cases = []
    with torch.inference_mode():
        for case in archived["cases"]:
            source, target = case["source"], case["target"]
            specs = [case["specs"][task] for task in TASKS]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
            updates = {}
            fitted, cosines, _, _, _ = sweep_pair(
                torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2,
                strengths=RANDOM_CONTROL_DOSES, record_updates=updates,
            )
            require(list(updates) == blocks and cosines == case["layer_basis_cosines"], "Random-control reference geometry differs")
            for i, alpha in enumerate(RANDOM_CONTROL_DOSES):
                old = case["doses"][DOSES.index(alpha)]
                for task in TASKS:
                    require(all(fitted[task][i][key] == old[task][key] for key in ("greedy_text", "target_hit", "source_hit"))
                            and fitted[task][i]["first_token_top5"][0]["id"] == old[task]["first_token_top5"][0]["id"],
                            f"Random-control reference readout differs for {case['id']}/{task}/{alpha}")
            rows, errors, alignment = read_rotated_month_controls(torch, model, tokenizer, specs, probes, updates, basis)
            norms = torch.stack([delta.norm(dim=-1) for delta in updates.values()], dim=1).tolist()
            controls = []
            for k, seed in enumerate(RANDOM_CONTROL_SEEDS):
                points = []
                for i, alpha in enumerate(RANDOM_CONTROL_DOSES):
                    point = {"alpha": alpha}
                    for j, task in enumerate(TASKS):
                        row = rows[(k * len(TASKS) + j) * dose_count + i]
                        point[task] = block_readout(row, row["token_probe"]["scores"])
                    points.append(point)
                controls.append({"seed": seed, "max_norm_error": round(errors[k], 8), "points": points})
            cases.append({"id": case["id"], "max_frame_alignment": alignment,
                          "reference_update_l2": {task: [[round(v, 6) for v in row] for row in norms[j*dose_count:(j+1)*dose_count]]
                                                  for j, task in enumerate(TASKS)},
                          "controls": controls})
            print(f"Measured random controls for {source} -> {target}", flush=True)
    return add_random_control(reference, {
        "reference_condition": WORDING_REFERENCE, "reference_sha256": digest(encode(archived)),
        "strengths": list(RANDOM_CONTROL_DOSES), "seeds": list(RANDOM_CONTROL_SEEDS), "blocks": blocks, "cases": cases,
    })


def add_component_controls(study, data):
    name = WORDING_REFERENCE
    require(data["reference_sha256"] == digest(encode(study["conditions"][name]))
            and data["token_probe_sha256"] == digest(encode(study["token_probes"][name])),
            "Component controls require the same fitted sweep and token scores")
    return {
        **study,
        "protocol": {**study["protocol"], "component_controls": (
            "Use the same final-token edit and fixed early strength 2. At each late block, change only the selected source "
            "or target coordinate toward its exchanged value and clamp the other coordinate to its clean value. "
            "Also measure a control with both late coordinates clamped to clean. Strength zero skips the late blocks."
        )},
        "component_controls": data,
    }


def replay_component_controls(torch, tokenizer, model, inputs, blocks, vectors, reference):
    archived = reference["conditions"][WORDING_REFERENCE]
    probes_reference = reference["token_probes"][WORDING_REFERENCE]
    schedule = archived["strength_schedule"]
    require(schedule["early_strength"] == 2 and blocks == schedule["early_blocks"] + schedule["late_blocks"]
            and schedule["early_blocks"][-1] == LAST_EARLY_BLOCK, "Unexpected component-control schedule")
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    cases = []
    with torch.inference_mode():
        for case in archived["cases"]:
            source, target = case["source"], case["target"]
            specs = [case["specs"][task] for task in TASKS]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
            controls = {}
            for name, component in LATE_COMPONENTS.items():
                # A positive strength activates the hold-clean hooks with no exchange term.
                strengths = (1.0,) if name == "hold_clean" else DOSES
                results, cosines, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2,
                    probes=probes, strengths=strengths, late_component=component,
                )
                require(cosines == case["layer_basis_cosines"], f"Component-control direction geometry differs for {case['id']}")
                points = []
                for i, alpha in enumerate(strengths):
                    point = {"alpha": alpha}
                    for task in TASKS:
                        row = results[task][i]
                        scores = row.pop("token_probe")["scores"]
                        if alpha == 0:
                            require(row == case["doses"][0][task], f"Component-control zero differs for {case['id']}/{task}")
                        point[task] = block_readout(row, scores)
                    points.append(point)
                controls[name] = {"max_coordinate_error": round(error, 8), "points": points}
            cases.append({"id": case["id"], "controls": controls})
            print(f"Measured coordinate controls for {source} -> {target}", flush=True)
    return add_component_controls(reference, {
        "reference_condition": WORDING_REFERENCE, "reference_sha256": digest(encode(archived)),
        "token_probe_sha256": digest(encode(probes_reference)), "components": {key: list(v) for key, v in LATE_COMPONENTS.items()},
        "strengths": list(DOSES), "cases": cases,
    })


def add_coordinate_grid(study, grid):
    require(grid["component_sha256"] == digest(encode(study["component_controls"])),
            "The coordinate grid requires the same one-coordinate controls")
    for name, wording in grid["wordings"].items():
        require(wording["reference_sha256"] == digest(encode(study["conditions"][name])),
                f"The coordinate grid requires the same prompt reference: {name}")
    return {
        **study,
        "protocol": {**study["protocol"], "coordinate_grid": (
            "Vary the source and target terms of the late coordinate clamp independently, on blocks 25–28 and the final query token. "
            "Hold the joint swap on blocks 12–24 at 2. Zero on either grid axis pins that coordinate to clean. "
            "Use all 12 directed pairs in the original wording and the three original uniform-2 number-only pairs in each paraphrase."
        )},
        "coordinate_grid": grid,
    }


def replay_coordinate_grid(torch, tokenizer, model, inputs, blocks, vectors, reference):
    original = reference["conditions"][WORDING_REFERENCE]
    components = reference["component_controls"]
    schedule = original["strength_schedule"]
    require(blocks == schedule["early_blocks"] + schedule["late_blocks"] and schedule["early_strength"] == 2,
            "Unexpected schedule for the coordinate grid")
    focus = [case["id"] for case in original["cases"] if case["doses"][DOSES.index(2)]["number"]["target_hit"]
             and not case["doses"][DOSES.index(2)]["holiday"]["target_hit"]]
    old = {case["id"]: case["controls"] for case in components["cases"]}
    month_index = {month: i for i, month in enumerate(inputs["args"])}
    strengths = COORDINATE_GRID_STRENGTHS
    wordings = {}
    with torch.inference_mode():
        for name in (WORDING_REFERENCE, *WORDING_TEMPLATES):
            archived = reference["conditions"][name]
            selected = [case for case in archived["cases"] if name == WORDING_REFERENCE or case["id"] in focus]
            cases = []
            for case in selected:
                case_id, source, target = (case[key] for key in ("id", "source", "target"))
                specs = [case["specs"][task] for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                basis = vectors[:, [month_index[source], month_index[target]]].transpose(1, 2)
                rows, errors = [], []
                for start in range(0, len(strengths), 3):
                    source_strengths = strengths[start:start + 3]
                    pair_strengths = [(alpha, beta) for alpha in source_strengths for beta in strengths]
                    results, cosines, error, _, _ = sweep_pair(
                        torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes,
                        strengths=strengths * len(source_strengths), late_coordinate_scales=pair_strengths,
                        late_coordinate_blocks=schedule["late_blocks"],
                    )
                    require(cosines == case["layer_basis_cosines"], f"Coordinate-grid directions differ for {name}/{case_id}")
                    errors.append(error)
                    for i, alpha in enumerate(source_strengths):
                        cells = []
                        for j, beta in enumerate(strengths):
                            cell = {"alpha": beta}
                            for task in TASKS:
                                row = results[task][i * len(strengths) + j]
                                point = block_readout(row, row["token_probe"]["scores"])
                                if alpha == beta and alpha > 0:
                                    saved = case["doses"][DOSES.index(alpha)][task]
                                    require(all(row[key] == saved[key] for key in ("greedy_text", "target_hit", "source_hit"))
                                            and row["first_token_top5"][0]["id"] == saved["first_token_top5"][0]["id"],
                                            f"Joint-coordinate control differs for {name}/{case_id}/{task}/{alpha}")
                                if name == WORDING_REFERENCE and (alpha == 0 or beta == 0):
                                    arm = "source_only" if alpha else ("target_only" if beta else "hold_clean")
                                    index = DOSES.index(alpha or beta)
                                    saved = old[case_id][arm]["points"][index][task]
                                    require(same_block_readout(point, saved),
                                            f"One-coordinate control differs for {case_id}/{task}/{alpha}/{beta}")
                                cell[task] = point
                            cells.append(cell)
                        rows.append({"source_strength": alpha, "cells": cells})
                cases.append({"id": case_id, "max_coordinate_error": round(max(errors), 8), "rows": rows})
                print(f"Measured {name} coordinate grid for {source} -> {target}", flush=True)
            wordings[name] = {"reference_sha256": digest(encode(archived)), "cases": cases}
    return add_coordinate_grid(reference, {
        "component_sha256": digest(encode(components)), "strengths": list(strengths),
        "strength_schedule": schedule, "focus_cases": focus, "wordings": wordings,
    })


def add_qwen_coordinate_grid(study, grid):
    require(study["blocks"] == grid["early_blocks"] + grid["late_blocks"]
            and grid["model_grid_sha256"] == digest(encode(study["model_grid"])),
            "The Qwen coordinate grid requires the same checkpoint, prompts and saved control")
    return {
        **study,
        "protocol": {**study["protocol"], "qwen_coordinate_grid": (
            "Match SmolLM2's original wording and independent source and target strengths on the last four "
            "blocks of Qwen's edited band. The earlier blocks have joint strength 2. "
            "The final query token is edited. Zero on an axis holds that coordinate at its clean value."
        )},
        "qwen_coordinate_grid": grid,
    }


def replay_qwen_coordinate_grid(torch, tokenizer, model, inputs, blocks, vectors, reference):
    legacy = reference["model_grid"]
    late_blocks = blocks[-4:]
    require(late_blocks == [18, 19, 20, 21] and legacy["prompt_prefixes"] == REORDERED_PREFIXES,
            "Unexpected Qwen comparison blocks or prompts")
    saved_cases = {case["id"]: case for case in legacy["cases"]}
    fixed_source_row = legacy["penultimate_strengths"].index(2)
    fixed_target_col = legacy["last_strengths"].index(2)
    months = inputs["args"]
    strengths = COORDINATE_GRID_STRENGTHS
    functions = {row["name"]: row for row in inputs["funcs"]}
    cases = []
    with torch.inference_mode():
        clean = month_clean_readouts(torch, tokenizer, model, months, functions, REORDERED_PREFIXES, TASKS)
        for month in months:
            for task in TASKS:
                require(all(clean[month][task][key] == legacy["clean_baselines"][month][task][key]
                            for key in ("prompt", "expected_answer", "greedy_text", "target_hit")),
                        f"Qwen clean baseline differs for {month}/{task}")
        for i, j in permutations(range(len(months)), 2):
            source, target = months[i], months[j]
            case_id = f"{source.lower()}-to-{target.lower()}"
            saved = saved_cases[case_id]["rows"][fixed_source_row]["cells"][fixed_target_col]
            specs = [{"task": task, "prompt": clean[source][task]["prompt"],
                      "prefix_characters": len(REORDERED_PREFIXES[task]),
                      "source_answer": clean[source][task]["expected_answer"], "target_answer": clean[target][task]["expected_answer"]}
                     for task in TASKS]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            basis = vectors[:, [i, j]].transpose(1, 2)
            rows, errors = [], []
            for start in range(0, len(strengths), 3):
                source_strengths = strengths[start:start + 3]
                pairs = [(alpha, beta) for alpha in source_strengths for beta in strengths]
                results, _, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes,
                    strengths=strengths * len(source_strengths), late_coordinate_scales=pairs,
                    late_coordinate_blocks=late_blocks,
                )
                errors.append(error)
                for k, alpha in enumerate(source_strengths):
                    cells = []
                    for l, beta in enumerate(strengths):
                        cell = {"alpha": beta}
                        for task in TASKS:
                            row = results[task][k * len(strengths) + l]
                            point = block_readout(row, row["token_probe"]["scores"])
                            if alpha == beta == 2:
                                require(same_block_readout(point, saved[task]),
                                        f"Qwen uniform-2 control differs for {case_id}/{task}")
                            cell[task] = point
                        cells.append(cell)
                    rows.append({"source_strength": alpha, "cells": cells})
            cases.append({"id": case_id, "source": source, "target": target,
                          "max_coordinate_error": round(max(errors), 8), "rows": rows})
            print(f"Measured Qwen coordinate grid for {source} -> {target}", flush=True)
    return add_qwen_coordinate_grid(reference, {
        "model_grid_sha256": digest(encode(legacy)), "early_blocks": blocks[:-4], "late_blocks": late_blocks,
        "early_strength": 2, "strengths": list(strengths), "cases": cases,
    })


def held_month_inputs(original):
    require(not set(original["args"]) & HELD_MONTH_ANSWERS.keys(), "Held-out months overlap Anthropic's four months")
    return {
        "args": list(HELD_MONTH_ANSWERS),
        "funcs": [{**function, "answers": {month: values[TASKS.index(function["name"])]
                                           for month, values in HELD_MONTH_ANSWERS.items()}}
                  for function in original["funcs"] if function["name"] in TASKS],
        "examples": original,
    }


def select_held_month_prefixes(torch, tokenizer, model, inputs):
    original = inputs["examples"]
    functions = {row["name"]: row for row in inputs["funcs"]}
    demonstrated = {row["name"]: row for row in original["funcs"]}
    candidates, prefix_options = [], []
    for order in HELD_PROMPT_ORDERS:
        examples = [original["args"][i] for i in order]
        prefixes = {
            task: "".join(f"{functions[task]['template'].format(arg=month)} {demonstrated[task]['answers'][month]}.\n"
                          for month in examples)
            for task in TASKS
        }
        clean = month_clean_readouts(torch, tokenizer, model, inputs["args"], functions, prefixes, TASKS)
        candidates.append({"example_order": examples,
                           "clean_hits": {task: sum(row[task]["target_hit"] for row in clean.values()) for task in TASKS}})
        prefix_options.append(prefixes)
    selected = {task: max(range(len(candidates)), key=lambda index: candidates[index]["clean_hits"][task]) for task in TASKS}
    prefixes = {task: prefix_options[index][task] for task, index in selected.items()}
    return prefixes, {"candidates": candidates, "selected_candidate": selected}


def add_held_month_grid(study, grid):
    require(grid["blocks"] == study["blocks"] and grid["template_source_sha256"] == TEMPLATES.sha256,
            "The held-out replay requires the same layer band and prompt source")
    prompt_method = (
        "Freeze the exact prompt prefixes previously selected on SmolLM2 and record the clean answers on Qwen."
        if "prompt_reference_sha256" in grid
        else "Choose the order of the original four examples for each task using unedited clean accuracy only, "
             "with ties going to the first candidate."
    )
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_grid": (
            "Keep the 7-by-7 source and target strengths fixed. Fit directions for four months outside Anthropic's "
            f"original evaluation set. Use the released templates. {prompt_method}"
        )},
        "held_month_grid": grid,
    }


def replay_held_month_grid(torch, tokenizer, model, inputs, blocks, vectors, reference, *, prompt_reference=None):
    late_blocks = blocks[-4:]
    expected_late = [18, 19, 20, 21] if prompt_reference is not None else [25, 26, 27, 28]
    require(late_blocks == expected_late, "Unexpected held-out edited band")
    functions = {row["name"]: row for row in inputs["funcs"]}
    months = inputs["args"]
    strengths = COORDINATE_GRID_STRENGTHS
    cases = []
    provenance = {}
    with torch.inference_mode():
        if prompt_reference is None:
            prefixes, selection = select_held_month_prefixes(torch, tokenizer, model, inputs)
        else:
            require(prompt_reference["held_out_months"] == months and prompt_reference["strengths"] == list(strengths)
                    and prompt_reference["template_source_sha256"] == TEMPLATES.sha256,
                    "The frozen SmolLM2 held-out prompt or grid reference differs")
            prefixes, selection = prompt_reference["prompt_prefixes"], prompt_reference["prompt_selection"]
            provenance["prompt_reference_sha256"] = digest(encode(prompt_reference))
        clean = month_clean_readouts(torch, tokenizer, model, months, functions, prefixes, TASKS)
        print(f"Held-out clean hits: {[(m, [row[t]['target_hit'] for t in TASKS]) for m, row in clean.items()]}", flush=True)
        for i, j in permutations(range(len(months)), 2):
            source, target = months[i], months[j]
            specs = [{"task": task, "prompt": clean[source][task]["prompt"], "prefix_characters": len(prefixes[task]),
                      "source_answer": clean[source][task]["expected_answer"], "target_answer": clean[target][task]["expected_answer"]}
                     for task in TASKS]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            basis = vectors[:, [i, j]].transpose(1, 2)
            symmetric, _, error, _, _ = sweep_pair(
                torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes, strengths=(2.0,),
            )
            rows, errors = [], [error]
            for start in range(0, len(strengths), 3):
                source_strengths = strengths[start:start + 3]
                pairs = [(alpha, beta) for alpha in source_strengths for beta in strengths]
                results, _, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes,
                    strengths=strengths * len(source_strengths), late_coordinate_scales=pairs, late_coordinate_blocks=late_blocks,
                )
                errors.append(error)
                for k, alpha in enumerate(source_strengths):
                    cells = []
                    for l, beta in enumerate(strengths):
                        cell = {"alpha": beta}
                        for task in TASKS:
                            row = results[task][k * len(strengths) + l]
                            point = block_readout(row, row["token_probe"]["scores"])
                            if alpha == beta == 2:
                                saved = symmetric[task][0]
                                require(same_block_readout(point, block_readout(saved, saved["token_probe"]["scores"])),
                                        f"Held-out scalar control differs for {source}/{target}/{task}")
                            cell[task] = point
                        cells.append(cell)
                    rows.append({"source_strength": alpha, "cells": cells})
            cases.append({"id": f"{source.lower()}-to-{target.lower()}", "source": source, "target": target,
                          "max_coordinate_error": round(max(errors), 8), "rows": rows})
            print(f"Measured held-out coordinate grid for {source} -> {target}", flush=True)
    return add_held_month_grid(reference, {
        "template_source_sha256": TEMPLATES.sha256, "holiday_label_source": HELD_HOLIDAY_SOURCE,
        "blocks": blocks, "late_blocks": late_blocks, "early_strength": 2, "strengths": list(strengths),
        "original_months": inputs["examples"]["args"], "held_out_months": months,
        "templates": {task: functions[task]["template"] for task in TASKS}, "prompt_prefixes": prefixes,
        "prompt_selection": selection, "clean_baselines": clean, "cases": cases, **provenance,
    })


def add_held_month_wording(study, wording):
    grid = study.get("held_month_grid")
    require(grid is not None and wording["reference_sha256"] == digest(encode(grid)),
            "The wording replay requires the archived held-out grid")
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_wording": (
            "Keep the held-out demonstrations, fitted directions, edited layers and final-token position fixed. "
            "Test both directed November/December swaps with the original queries and six query paraphrases. "
            "Test both previously observed fixed-contrast comparisons without tuning strengths on the new queries."
        )},
        "held_month_wording": wording,
    }


def add_held_month_wording_grid(study, grid):
    wording = study.get("held_month_wording")
    require(wording is not None and grid["reference_sha256"] == digest(encode(wording)),
            "The local strength grid requires its archived wording replay")
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_wording_grid": (
            "Sweep independent strengths from 1.5 to 2.5 on the last four edited blocks. Use the original queries "
            "and the two paraphrases that passed both models' clean baselines and preserved both final tokens. "
            "Replay both November/December directions and anchor each grid to the measured 2 / 2 point."
        )},
        "held_month_wording_grid": grid,
    }


def replay_held_month_wording(torch, tokenizer, model, inputs, blocks, vectors, reference, *, strength_grid=False):
    grid = reference["held_month_grid"]
    prefixes = grid["prompt_prefixes"]
    templates = {"original": grid["templates"], **HELD_QUERY_WORDINGS}
    settings = HELD_WORDING_SETTINGS
    prior_wordings = {}
    if strength_grid:
        wording = reference["held_month_wording"]
        prior_wordings = {row["id"]: row for row in wording["wordings"]}
        templates = {name: wording["templates"][name] for name in HELD_WORDING_GRID_NAMES}
        settings = HELD_WORDING_GRID_SETTINGS
    functions = {row["name"]: row for row in inputs["funcs"]}
    case_grid = {row["id"]: row for row in grid["cases"]}
    axis = grid["strengths"]
    cases = []
    with torch.inference_mode():
        for name, queries in templates.items():
            wording_functions = {task: {**functions[task], "template": queries[task]} for task in TASKS}
            clean = month_clean_readouts(torch, tokenizer, model, HELD_WORDING_MONTHS, wording_functions, prefixes, TASKS)
            for month, answers in clean.items():
                for task, row in answers.items():
                    token = tokenizer.encode(row["prompt"], add_special_tokens=False)[-1]
                    row["edited_token"] = {"id": token, "text": tokenizer.decode([token])}
                    if name == "original":
                        saved = grid["clean_baselines"][month][task]
                        require(all(row[key] == saved[key] for key in ("prompt", "expected_answer", "greedy_text", "target_hit")),
                                f"Clean wording anchor differs for {month}/{task}")
                    if strength_grid:
                        saved = prior_wordings[name]["clean_baselines"][month][task]
                        original = prior_wordings["original"]["clean_baselines"][month][task]
                        require(row["target_hit"] and row["edited_token"] == original["edited_token"]
                                and all(row[key] == saved[key] for key in
                                        ("prompt", "expected_answer", "greedy_text", "edited_token")),
                                f"Strength-grid baseline or edit token differs for {name}/{month}/{task}")
            swaps = []
            for source, target in permutations(HELD_WORDING_MONTHS, 2):
                case_id = f"{source.lower()}-to-{target.lower()}"
                specs = [{"task": task, "prompt": clean[source][task]["prompt"], "prefix_characters": len(prefixes[task]),
                          "source_answer": clean[source][task]["expected_answer"], "target_answer": clean[target][task]["expected_answer"]}
                         for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                i, j = (inputs["args"].index(month) for month in (source, target))
                basis = vectors[:, [i, j]].transpose(1, 2)
                points, errors = [], []
                for offset in range(0, len(settings), 10):
                    batch = settings[offset:offset + 10]
                    results, _, error, _, clean_probes = sweep_pair(
                        torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=grid["early_strength"],
                        probes=probes, strengths=tuple(alpha for alpha, _ in batch),
                        late_coordinate_scales=batch, late_coordinate_blocks=grid["late_blocks"],
                    )
                    errors.append(error)
                    for k, (alpha, beta) in enumerate(batch):
                        row = {task: results[task][k] for task in TASKS}
                        if name == "original" and alpha in axis and beta in axis:
                            saved = case_grid[case_id]["rows"][axis.index(alpha)]["cells"][axis.index(beta)]
                            require(all(same_block_readout(block_readout(row[task], row[task]["token_probe"]["scores"]), saved[task])
                                        for task in TASKS), f"Wording anchor differs for {case_id}/{alpha}/{beta}")
                        if strength_grid and alpha == beta == 2:
                            archived = next(swap for swap in prior_wordings[name]["swaps"] if swap["id"] == case_id)
                            saved = archived["points"][HELD_WORDING_SETTINGS.index((2, 2))]
                            require(all(same_block_readout(block_readout(row[task], row[task]["token_probe"]["scores"]),
                                                           block_readout(saved[task], saved[task]["token_probe"]["scores"]))
                                        for task in TASKS), f"Strength-grid anchor differs for {name}/{case_id}")
                        points.append({"source_strength": alpha, "target_strength": beta, **row})
                swaps.append({"id": case_id, "source": source, "target": target, "points": points,
                              "clean_source_probes": clean_probes, "max_coordinate_error": round(max(errors), 8)})
            cases.append({"id": name, "clean_baselines": clean, "swaps": swaps})
            print(f"Measured held-out wording {name}: "
                  f"{[(m, [row[t]['target_hit'] for t in TASKS]) for m, row in clean.items()]}", flush=True)
    if strength_grid:
        return add_held_month_wording_grid(reference, {
            "reference_sha256": digest(encode(wording)), "axis": list(HELD_WORDING_GRID_AXIS),
            "templates": templates, "wordings": cases,
        })
    return add_held_month_wording(reference, {
        "reference_sha256": digest(encode(grid)), "templates": templates, "wordings": cases,
    })


def add_held_month_layer_subsets(study, data):
    grid = study.get("held_month_wording_grid")
    require(grid is not None and data["reference_sha256"] == digest(encode(grid)),
            "The layer subset replay requires its archived strength grid")
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_layer_subsets": (
            "Assign either 2 / 2 or 2.25 / 1.75 independently to each of the last four edited blocks. "
            "Both settings preserve the same fitted coordinate contrast. "
            "Replay both swap directions and all three archived wordings with earlier strengths held at 2."
        )},
        "held_month_layer_subsets": data,
    }


def replay_held_month_layer_subsets(torch, tokenizer, model, inputs, blocks, vectors, reference):
    grid = reference["held_month_grid"]
    prior = reference["held_month_wording_grid"]
    late = grid["late_blocks"]
    require(len(late) == 4 and sum(HELD_LAYER_BASE) == sum(HELD_LAYER_ALTERNATE), "Unexpected layer subset settings")
    masks = range(1 << len(late))
    schedules = {block: [HELD_LAYER_ALTERNATE if mask & (1 << i) else HELD_LAYER_BASE for mask in masks]
                 for i, block in enumerate(late)}
    wordings = []
    with torch.inference_mode():
        for wording in prior["wordings"]:
            clean = wording["clean_baselines"]
            swaps = []
            for swap in wording["swaps"]:
                source, target = swap["source"], swap["target"]
                specs = [{"task": task, "prompt": clean[source][task]["prompt"],
                          "prefix_characters": len(grid["prompt_prefixes"][task]),
                          "source_answer": clean[source][task]["expected_answer"],
                          "target_answer": clean[target][task]["expected_answer"]} for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                i, j = (inputs["args"].index(month) for month in (source, target))
                basis = vectors[:, [i, j]].transpose(1, 2)
                results, _, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=grid["early_strength"],
                    probes=probes, strengths=(grid["early_strength"],) * len(masks), per_block_coordinate_scales=schedules,
                )
                for index, pair in ((masks.start, HELD_LAYER_BASE), (masks.stop - 1, HELD_LAYER_ALTERNATE)):
                    saved = swap["points"][HELD_WORDING_GRID_SETTINGS.index(pair)]
                    for task in TASKS:
                        actual = results[task][index]
                        require(same_block_readout(block_readout(actual, actual["token_probe"]["scores"]),
                                                   block_readout(saved[task], saved[task]["token_probe"]["scores"])),
                                f"Layer subset endpoint differs for {wording['id']}/{swap['id']}/{task}/{pair}")
                swaps.append({"id": swap["id"], "max_coordinate_error": round(error, 8),
                              "points": [{"mask": mask, **{task: results[task][mask] for task in TASKS}} for mask in masks]})
            wordings.append({"id": wording["id"], "swaps": swaps})
            print(f"Measured all layer subsets for {wording['id']}", flush=True)
    return add_held_month_layer_subsets(reference, {
        "reference_sha256": digest(encode(prior)), "late_blocks": late, "base": list(HELD_LAYER_BASE),
        "alternate": list(HELD_LAYER_ALTERNATE), "wordings": wordings,
    })


def add_held_month_final_block_sweep(study, data):
    anchor = study.get("held_month_layer_subsets")
    require(anchor is not None and data["reference_sha256"] == digest(encode(anchor)),
            "The final edited block sweep requires its archived layer assignments")
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_final_block_sweep": (
            "Vary the last edited block from 2 / 2 to 2.25 / 1.75 in 1/32 source-strength steps, holding the strength sum at 4. "
            "Sweep in all eight archived assignments to the preceding three edited blocks. "
            "Record the best first token when single-token spellings of the target month are masked during readout."
        )},
        "held_month_final_block_sweep": data,
    }


def replay_held_month_final_block_sweep(torch, tokenizer, model, inputs, blocks, vectors, reference):
    grid = reference["held_month_grid"]
    prior = reference["held_month_layer_subsets"]
    late = prior["late_blocks"]
    axis = HELD_FINAL_BLOCK_AXIS
    backgrounds = range(1 << (len(late) - 1))
    wordings = []
    with torch.inference_mode():
        for anchor, wording in zip(prior["wordings"], reference["held_month_wording_grid"]["wordings"], strict=True):
            clean = wording["clean_baselines"]
            swaps = []
            for anchored, swap in zip(anchor["swaps"], wording["swaps"], strict=True):
                source, target = swap["source"], swap["target"]
                specs = [{"task": task, "prompt": clean[source][task]["prompt"],
                          "prefix_characters": len(grid["prompt_prefixes"][task]),
                          "source_answer": clean[source][task]["expected_answer"],
                          "target_answer": clean[target][task]["expected_answer"]} for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                i, j = (inputs["args"].index(month) for month in (source, target))
                basis = vectors[:, [i, j]].transpose(1, 2)
                contexts, errors = [], []
                for start in range(0, len(backgrounds), 2):
                    batch = backgrounds[start:start + 2]
                    settings = [(mask, alpha) for mask in batch for alpha in axis]
                    schedules = {block: [HELD_LAYER_ALTERNATE if mask & (1 << k) else HELD_LAYER_BASE
                                         for mask, _ in settings] for k, block in enumerate(late[:-1])}
                    schedules[late[-1]] = [(alpha, 4 - alpha) for _, alpha in settings]
                    results, _, error, _, _ = sweep_pair(
                        torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=grid["early_strength"],
                        probes=probes, strengths=(grid["early_strength"],) * len(settings), per_block_coordinate_scales=schedules,
                    )
                    errors.append(error)
                    for background_index, mask in enumerate(batch):
                        points = []
                        for step, alpha in enumerate(axis):
                            row = {task: results[task][background_index * len(axis) + step] for task in TASKS}
                            if step in (0, len(axis) - 1):
                                saved = anchored["points"][mask | (len(backgrounds) if step else 0)]
                                for task in TASKS:
                                    a, b = row[task], saved[task]
                                    require(same_block_readout(block_readout(a, a["token_probe"]["scores"]),
                                                               block_readout(b, b["token_probe"]["scores"])),
                                            f"Final-block endpoint differs for {wording['id']}/{swap['id']}/{mask}/{task}")
                            points.append({"source_strength": alpha, **row})
                        contexts.append({"background_mask": mask, "points": points})
                swaps.append({"id": swap["id"], "max_coordinate_error": round(max(errors), 8), "contexts": contexts})
                print(f"Measured final-block sweep for {wording['id']} / {swap['id']}", flush=True)
            wordings.append({"id": wording["id"], "swaps": swaps})
    return add_held_month_final_block_sweep(reference, {
        "reference_sha256": digest(encode(prior)), "late_blocks": late, "axis": list(axis), "wordings": wordings,
    })


def add_held_month_final_block_sites(study, data):
    anchor = study.get("held_month_final_block_sweep")
    require(anchor is not None and data["reference_sha256"] == digest(encode(anchor)),
            "The token-site replay requires its archived final-block sweep")
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_final_block_sites": (
            "Keep all earlier edits at the final query token. At the last edited block, compare the final query token, "
            "the query's source-month token, both sites, and no edit at that block. "
            "Repeat on the all-base background and with only the preceding block at 2.25 / 1.75."
        )},
        "held_month_final_block_sites": data,
    }


def replay_held_month_final_block_sites(torch, tokenizer, model, inputs, blocks, vectors, reference):
    grid = reference["held_month_grid"]
    prior = reference["held_month_final_block_sweep"]
    late, axis = prior["late_blocks"], prior["axis"]
    wordings = []
    with torch.inference_mode():
        for anchor, wording in zip(prior["wordings"], reference["held_month_wording_grid"]["wordings"], strict=True):
            clean, swaps = wording["clean_baselines"], []
            for anchored, swap in zip(anchor["swaps"], wording["swaps"], strict=True):
                source, target = swap["source"], swap["target"]
                specs = []
                for task in TASKS:
                    prompt, prefix = clean[source][task]["prompt"], len(grid["prompt_prefixes"][task])
                    require(prompt[prefix:].count(source) == 1, "Expected a unique source month in the query")
                    start = prompt.index(source, prefix)
                    specs.append({"task": task, "prompt": prompt, "prefix_characters": prefix, "month_span": (start, start + len(source)),
                                  "source_answer": clean[source][task]["expected_answer"],
                                  "target_answer": clean[target][task]["expected_answer"]})
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                i, j = (inputs["args"].index(month) for month in (source, target))
                basis = vectors[:, [i, j]].transpose(1, 2)
                contexts, site_tokens = [], None
                for background in HELD_FINAL_SITE_BACKGROUNDS:
                    rows = []
                    for site in HELD_FINAL_SITES:
                        values = axis[:1] if site == "omitted" else axis
                        schedules = {block: [HELD_LAYER_ALTERNATE if background & (1 << k) else HELD_LAYER_BASE] * len(values)
                                     for k, block in enumerate(late[:-1])}
                        schedules[late[-1]] = [(alpha, 4 - alpha) for alpha in values]
                        result, _, error, counts, _ = sweep_pair(
                            torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=grid["early_strength"],
                            probes=probes, strengths=(grid["early_strength"],) * len(values), per_block_coordinate_scales=schedules,
                            block_sites={late[-1]: site},
                        )
                        if site_tokens is None:
                            site_tokens = {task: {key: counts[task][key] for key in ("month", "final")} for task in TASKS}
                        points = []
                        for step, alpha in enumerate(values):
                            measured = {task: result[task][step] for task in TASKS}
                            if site == "final":
                                saved = anchored["contexts"][background]["points"][step]
                                for task in TASKS:
                                    a, b = measured[task], saved[task]
                                    require(same_block_readout(block_readout(a, a["token_probe"]["scores"]),
                                                               block_readout(b, b["token_probe"]["scores"])),
                                            f"Final-token site anchor differs for {wording['id']}/{swap['id']}/{background}/{task}")
                            points.append({"source_strength": alpha if site != "omitted" else None, **measured})
                        rows.append({"site": site, "max_coordinate_error": round(error, 8), "points": points})
                    contexts.append({"background_mask": background, "sites": rows})
                swaps.append({"id": swap["id"], "token_sites": site_tokens, "contexts": contexts})
                print(f"Measured last-block token sites for {wording['id']} / {swap['id']}", flush=True)
            wordings.append({"id": wording["id"], "swaps": swaps})
    return add_held_month_final_block_sites(reference, {
        "reference_sha256": digest(encode(prior)), "late_blocks": late, "axis": axis, "wordings": wordings,
    })


def add_held_month_coordinate_components(study, data):
    sites = study.get("held_month_final_block_sites")
    require(sites is not None and data["reference_sha256"] == digest(encode(sites)),
            "The coordinate component replay needs the archived last-block site controls")
    return {
        **study,
        "protocol": {**study["protocol"], "held_month_coordinate_components": (
            "Measure the live source and target coordinates at the final query token after earlier edits. "
            "Split the final clamp's requested update into its coordinate mean and equal-and-opposite remainder. "
            "Apply the mean alone, the remainder alone, or both at four gains, using the same two archived clamp settings. "
            "Record the live, full requested, and realized coordinate pairs, and reproduce the omission and full-clamp controls."
        )},
        "held_month_coordinate_components": data,
    }


def measure_month_coordinate_parts(torch, tokenizer, model, blocks, basis, specs, probes, *, late, background, pair, gains,
                                   early_strength, include_omitted):
    settings = [(mode, gain) for mode in HELD_COORDINATE_MODES for gain in gains]
    if include_omitted:
        settings.insert(0, ("full", 0.0))
    mixing = [tuple(gain * part for part in HELD_COORDINATE_MODES[mode]) for mode, gain in settings]
    schedules = {block: [HELD_LAYER_ALTERNATE if background & (1 << k) else HELD_LAYER_BASE] * len(settings)
                 for k, block in enumerate(late[:-1])}
    schedules[late[-1]] = [pair] * len(settings)
    trace = {}
    result, _, error, _, _ = sweep_pair(
        torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=early_strength,
        probes=probes, strengths=(early_strength,) * len(settings), per_block_coordinate_scales=schedules,
        coordinate_mix=(late[-1], mixing), coordinate_trace=trace,
    )
    return settings, result, trace, error


def replay_held_month_coordinate_components(torch, tokenizer, model, inputs, blocks, vectors, reference):
    grid = reference["held_month_grid"]
    anchor = reference["held_month_final_block_sites"]
    late = anchor["late_blocks"]
    panels = []
    with torch.inference_mode():
        for archived, wording in zip(anchor["wordings"], reference["held_month_wording_grid"]["wordings"], strict=True):
            clean, swaps = wording["clean_baselines"], []
            for anchor_swap, swap in zip(archived["swaps"], wording["swaps"], strict=True):
                source, target = swap["source"], swap["target"]
                specs = [{"task": task, "prompt": clean[source][task]["prompt"],
                          "prefix_characters": len(grid["prompt_prefixes"][task]),
                          "source_answer": clean[source][task]["expected_answer"],
                          "target_answer": clean[target][task]["expected_answer"]} for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                i, j = (inputs["args"].index(month) for month in (source, target))
                basis = vectors[:, [i, j]].transpose(1, 2)
                contexts = []
                for background, saved in zip(HELD_FINAL_SITE_BACKGROUNDS, anchor_swap["contexts"], strict=True):
                    curves = []
                    for endpoint, pair in HELD_COORDINATE_ENDPOINTS.items():
                        settings, result, trace, error = measure_month_coordinate_parts(
                            torch, tokenizer, model, blocks, basis, specs, probes, late=late, background=background, pair=pair,
                            gains=HELD_COORDINATE_GAINS, early_strength=grid["early_strength"], include_omitted=endpoint == "base",
                        )
                        points = []
                        for step, (mode, gain) in enumerate(settings):
                            point = {"mode": "omitted" if gain == 0 else mode, "gain": gain}
                            for task_index, task in enumerate(TASKS):
                                row = result[task][step]
                                if mode == "full" and gain in (0, 1):
                                    site = saved["sites"][HELD_FINAL_SITES.index("omitted" if gain == 0 else "final")]
                                    old = site["points"][0 if gain == 0 or endpoint == "base" else -1][task]
                                    require(same_block_readout(block_readout(row, row["token_probe"]["scores"]),
                                                               block_readout(old, old["token_probe"]["scores"])),
                                            f"Coordinate component anchor differs for {wording['id']}/{swap['id']}/{endpoint}/{task}")
                                offset = task_index * len(settings) + step
                                coords = {key: [round(value, 8) for value in rows[offset]] for key, rows in trace.items()}
                                point[task] = {key: value for key, value in row.items() if key != "first_token_top5"}
                                point[task]["first_token"] = row["first_token_top5"][0]
                                point[task]["coordinates"] = coords
                            points.append(point)
                        curves.append({"endpoint": endpoint, "max_coordinate_error": round(error, 8), "points": points})
                    contexts.append({"background_mask": background, "curves": curves})
                swaps.append({"id": swap["id"], "contexts": contexts})
                print(f"Measured last-block coordinate components for {wording['id']} / {swap['id']}", flush=True)
            panels.append({"id": wording["id"], "swaps": swaps})
    return add_held_month_coordinate_components(reference, {
        "reference_sha256": digest(encode(anchor)), "late_blocks": late, "wordings": panels,
    })


def published_component_sources(study):
    if study["id"] == MODEL_STUDIES["qwen05"]:
        require("model_grid" in study and "qwen_coordinate_grid" in study,
                "The Qwen published month components require the archived model and coordinate grids")
        prompts, control = study["model_grid"], study["qwen_coordinate_grid"]
        uniform = control["strengths"].index(2)
        old = {case["id"]: case["rows"][uniform]["cells"][uniform] for case in control["cases"]}
    else:
        require(WORDING_REFERENCE in study["conditions"],
                "The SmolLM2 published month components require the archived early-2 sweep")
        prompts = control = study["conditions"][WORDING_REFERENCE]
        old = {case["id"]: case["doses"][DOSES.index(2)] for case in control["cases"]}
    return prompts, control, old


def add_published_month_components(study, data):
    prompts, control, _ = published_component_sources(study)
    require(data["prompt_sha256"] == digest(encode(prompts)) and data["control_sha256"] == digest(encode(control))
            and data["template_sha256"] == TEMPLATES.sha256, "Unexpected component-panel inputs")
    return {
        **study,
        "protocol": {**study["protocol"], "published_month_components": (
            "Replay the shared-shift and gap-only last-block interventions on all directed pairs of Anthropic's four "
            "published months. Use the same archived few-shot prompts in both models. Hold earlier edits at strength 2 or "
            "change just the preceding block, then assess each component and the full edit at half and full gain."
        )},
        "published_month_components": data,
    }


def replay_published_month_components(torch, tokenizer, model, inputs, blocks, vectors, reference):
    prompts, control, previous = published_component_sources(reference)
    late = blocks[-4:]
    months = inputs["args"]
    functions = {row["name"]: row for row in inputs["funcs"]}
    cases = []
    with torch.inference_mode():
        clean = month_clean_readouts(torch, tokenizer, model, months, functions, prompts["prompt_prefixes"], TASKS)
        for month in months:
            for task in TASKS:
                require(all(clean[month][task][key] == prompts["clean_baselines"][month][task][key]
                            for key in ("prompt", "greedy_text", "expected_answer", "target_hit")),
                        f"Published month clean control differs for {month}/{task}")
        for i, j in permutations(range(len(months)), 2):
            source, target = months[i], months[j]
            case_id = f"{source.lower()}-to-{target.lower()}"
            specs = [{"task": task, "prompt": clean[source][task]["prompt"],
                      "prefix_characters": len(prompts["prompt_prefixes"][task]), "source_answer": functions[task]["answers"][source],
                      "target_answer": functions[task]["answers"][target]} for task in TASKS]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            basis = vectors[:, [i, j]].transpose(1, 2)
            contexts = []
            for background in HELD_FINAL_SITE_BACKGROUNDS:
                endpoints, omitted = {}, None
                for endpoint, pair in HELD_COORDINATE_ENDPOINTS.items():
                    settings, result, trace, error = measure_month_coordinate_parts(
                        torch, tokenizer, model, blocks, basis, specs, probes, late=late, background=background, pair=pair,
                        gains=PUBLISHED_COMPONENT_GAINS, early_strength=2, include_omitted=endpoint == "base",
                    )
                    points = []
                    for step, (mode, gain) in enumerate(settings):
                        point = {"mode": mode, "gain": gain}
                        for task_index, task in enumerate(TASKS):
                            row = result[task][step]
                            scores = row["token_probe"]["scores"]
                            if background == 0 and endpoint == "base" and mode == "full" and gain == 1:
                                old = previous[case_id][task]
                                require((row["greedy_text"], row["target_hit"]) == (old["greedy_text"], old["target_hit"])
                                        and ("target_answer_rank" not in old or same_block_readout(block_readout(row, scores), old)),
                                        f"Published month uniform control differs for {case_id}/{task}")
                            offset = task_index * len(settings) + step
                            point[task] = {**block_readout(row, scores), "source_hit": row["source_hit"],
                                           "actual": [round(value, 8) for value in trace["actual"][offset]],
                                           "source_minus_target_answer_logit": round(
                                               scores["source_answer"]["logit"] - scores["target_answer"]["logit"], 6)}
                        if gain:
                            points.append(point)
                        else:
                            omitted = {task: point[task] for task in TASKS}
                    endpoints[endpoint] = {
                        "points": points, "max_coordinate_error": round(error, 8),
                        **{key: {task: [round(v, 8) for v in trace[key][index * len(settings)]]
                                 for index, task in enumerate(TASKS)} for key in ("live", "full_target")},
                    }
                contexts.append({"background_mask": background, "omitted": omitted, "endpoints": endpoints})
            cases.append({"id": case_id, "source": source, "target": target, "contexts": contexts})
            print(f"Measured published month components for {source} / {target}", flush=True)
    return add_published_month_components(reference, {
        "prompt_sha256": digest(encode(prompts)), "control_sha256": digest(encode(control)), "template_sha256": TEMPLATES.sha256,
        "late_blocks": late, "cases": cases,
    })


def add_published_month_norm_controls(study, data):
    anchor = study.get("published_month_components")
    require(anchor is not None and data["reference_sha256"] == digest(encode(anchor)), "Norm controls need the published component run")
    return {
        **study,
        "protocol": {**study["protocol"], "published_month_norm_controls": (
            "Repeat the six published-pair witnesses with the same earlier edits and selected component. "
            "Compare each fitted edit with two signed right-angle rotations inside the fitted plane and four seeded "
            "rotations into planes orthogonal to it. Match the realized hidden update norm per prompt and gain."
        )},
        "published_month_norm_controls": data,
    }


def add_published_month_angle_sweep(study, data):
    anchor = study.get("published_month_norm_controls")
    require(anchor is not None and data["reference_sha256"] == digest(encode(anchor)),
            "The angle sweep needs the archived norm controls")
    return {
        **study,
        "protocol": {**study["protocol"], "published_month_angle_sweep": (
            "Rotate each fitted last-block update in the fitted plane in 30-degree steps at half and full gain. "
            "Measure the signed angle and realized norm. Preserve the previous query, earlier edits, and fitted component. "
            "Check the omission and the 0, 90, and 270 degree readouts against the archived norm controls."
        )},
        "published_month_angle_sweep": data,
    }


def replay_published_month_norm_controls(torch, tokenizer, model, inputs, blocks, vectors, reference, *, angle_sweep=False):
    anchor = reference["published_month_norm_controls" if angle_sweep else "published_month_components"]
    prompts, _, _ = published_component_sources(reference)
    clean = prompts["clean_baselines"]
    late = anchor["late_blocks"]
    directions = PUBLISHED_MONTH_ANGLES if angle_sweep else MONTH_NORM_DIRECTIONS
    archived_angles = {0: "fitted", 90: "in_plane_positive", 270: "in_plane_negative"}
    cases = []
    with torch.inference_mode():
        for case in anchor["cases"]:
            case_id = case["id"]
            if case_id not in PUBLISHED_NORM_WITNESSES:
                continue
            endpoint, mode = PUBLISHED_NORM_WITNESSES[case_id]
            source, target = case["source"], case["target"]
            specs = [{"task": task, "prompt": clean[source][task]["prompt"],
                      "prefix_characters": len(prompts["prompt_prefixes"][task]), "source_answer": clean[source][task]["expected_answer"],
                      "target_answer": clean[target][task]["expected_answer"]} for task in TASKS]
            probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
            i, j = (inputs["args"].index(month) for month in (source, target))
            basis = vectors[:, [i, j]].transpose(1, 2)
            contexts = []
            for saved in case["contexts"]:
                background = saved["background_mask"]
                settings = [(directions[0], 0.0)] + [(direction, gain) for gain in PUBLISHED_COMPONENT_GAINS for direction in directions]
                mixing = [tuple(gain * value for value in HELD_COORDINATE_MODES[mode]) for _, gain in settings]
                schedule = {block: [HELD_LAYER_ALTERNATE if background & (1 << index) else HELD_LAYER_BASE] * len(settings)
                            for index, block in enumerate(late[:-1])}
                schedule[late[-1]] = [HELD_COORDINATE_ENDPOINTS[endpoint]] * len(settings)
                trace = {}
                result, _, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes,
                    strengths=(2.0,) * len(settings), per_block_coordinate_scales=schedule, coordinate_mix=(late[-1], mixing),
                    coordinate_controls=[direction for direction, _ in settings], norm_trace=trace,
                )
                points = []
                for step, (direction, gain) in enumerate(settings):
                    point = {"direction": "omitted" if gain == 0 else direction, "gain": gain}
                    old = None
                    if angle_sweep and direction in archived_angles:
                        key = archived_angles[direction] if gain else "omitted"
                        old = next(p for p in saved["points"] if (p["direction"], p["gain"]) == (key, gain))
                    elif direction == "fitted":
                        old = (next(p for p in saved["endpoints"][endpoint]["points"] if (p["mode"], p["gain"]) == (mode, gain))
                               if gain else saved["omitted"])
                    for task_index, task in enumerate(TASKS):
                        row = result[task][step]
                        measured = block_readout(row, row["token_probe"]["scores"])
                        if old is not None:
                            require(same_block_readout(measured, old[task]),
                                    f"Rotated control fitted anchor differs for {case_id}/{background}/{gain}/{task}")
                        offset = task_index * len(settings) + step
                        point[task] = {**measured, "source_hit": row["source_hit"],
                                       **{key: round(values[offset], 8) for key, values in trace.items()}}
                    points.append(point)
                contexts.append({"background_mask": background, "max_coordinate_error": round(error, 8), "points": points})
            cases.append({"id": case_id, "source": source, "target": target, "endpoint": endpoint, "mode": mode, "contexts": contexts})
            print(f"Measured {'angles' if angle_sweep else 'norm-matched controls'} for {source} / {target}", flush=True)
    data = {"reference_sha256": digest(encode(anchor)), "late_blocks": late, "cases": cases}
    return add_published_month_angle_sweep(reference, data) if angle_sweep else add_published_month_norm_controls(reference, data)


def frozen_recovery_angles(anchor):
    targets = []
    for case in anchor["cases"]:
        for context in case["contexts"]:
            points = {(p["direction"], p["gain"]): p for p in context["points"]}
            if not all(points["omitted", 0][task]["target_hit"] for task in TASKS):
                continue
            for gain in reversed(PUBLISHED_COMPONENT_GAINS):
                fitted = points[0, gain]
                if not fitted["number"]["target_hit"] or fitted["holiday"]["target_hit"]:
                    continue
                correct = [angle for angle in PUBLISHED_MONTH_ANGLES if all(points[angle, gain][task]["target_hit"] for task in TASKS)]
                if correct:
                    angle = min(correct, key=lambda value: (min(value, 360 - value), value))
                    require(angle not in (0, 180), "The frozen angle needs a distinct mirror")
                    targets.append({"case_id": case["id"], "background_mask": context["background_mask"],
                                    "selection_gain": gain, "frozen_angle": angle, "mirror_angle": (-angle) % 360})
                    break
    return targets


def add_published_month_angle_transfer(study, data):
    anchor = study.get("published_month_angle_sweep")
    require(anchor is not None and data["reference_sha256"] == digest(encode(anchor)), "Angle transfer needs the archived angle sweep")
    return {
        **study,
        "protocol": {**study["protocol"], "published_month_angle_transfer": (
            "Choose a recovery angle from the original wording only. Use the shortest measured rotation at the largest "
            "gain showing an omission-to-fitted holiday loss with a recovery. Replay the angle and its signed mirror "
            "at half and full gain on the original and two reworded queries. Keep the earlier edits and update rule fixed, "
            "and measure each wording's unedited baselines."
        )},
        "published_month_angle_transfer": data,
    }


def replay_published_month_angle_transfer(torch, tokenizer, model, inputs, blocks, vectors, reference):
    anchor = reference["published_month_angle_sweep"]
    prompts, _, _ = published_component_sources(reference)
    prefixes, late, months = prompts["prompt_prefixes"], anchor["late_blocks"], inputs["args"]
    archived_cases = {case["id"]: case for case in anchor["cases"]}
    functions = {row["name"]: row for row in inputs["funcs"]}
    selections = frozen_recovery_angles(anchor)
    baseline_panels, cases = {}, []
    with torch.inference_mode():
        for wording in PUBLISHED_ANGLE_WORDINGS:
            templates = {task: functions[task]["template"] for task in TASKS} if wording == "original" else HELD_QUERY_WORDINGS[wording]
            queries = {task: {**functions[task], "template": templates[task]} for task in TASKS}
            clean = month_clean_readouts(torch, tokenizer, model, months, queries, prefixes, TASKS)
            baseline_panels[wording] = {
                month: {task: {
                    **{key: row[key] for key in ("prompt", "expected_answer", "greedy_text", "target_hit")},
                    "final_token_id": tokenizer.encode(row["prompt"], add_special_tokens=False)[-1],
                } for task, row in rows.items()} for month, rows in clean.items()
            }
        for selection in selections:
            old_case = archived_cases[selection["case_id"]]
            source, target, endpoint, mode = (old_case[key] for key in ("source", "target", "endpoint", "mode"))
            background = selection["background_mask"]
            old = next(ctx for ctx in old_case["contexts"] if ctx["background_mask"] == background)
            i, j = months.index(source), months.index(target)
            basis = vectors[:, [i, j]].transpose(1, 2)
            angles = (0, selection["frozen_angle"], selection["mirror_angle"])
            settings = [(0, 0.0)] + [(angle, gain) for gain in PUBLISHED_COMPONENT_GAINS for angle in angles]
            mixing = [tuple(gain * value for value in HELD_COORDINATE_MODES[mode]) for _, gain in settings]
            schedule = {block: [HELD_LAYER_ALTERNATE if background & (1 << index) else HELD_LAYER_BASE] * len(settings)
                        for index, block in enumerate(late[:-1])}
            schedule[late[-1]] = [HELD_COORDINATE_ENDPOINTS[endpoint]] * len(settings)
            panels = []
            for wording, clean in baseline_panels.items():
                specs = [{"task": task, "prompt": clean[source][task]["prompt"], "prefix_characters": len(prefixes[task]),
                          "source_answer": clean[source][task]["expected_answer"],
                          "target_answer": clean[target][task]["expected_answer"]} for task in TASKS]
                probes = [month_probe_spec(tokenizer, source, target, spec) for spec in specs]
                trace = {}
                result, _, error, _, _ = sweep_pair(
                    torch, model, tokenizer, blocks, basis, specs, "only_final_token", early_strength=2, probes=probes,
                    strengths=(2.0,) * len(settings), per_block_coordinate_scales=schedule, coordinate_mix=(late[-1], mixing),
                    coordinate_controls=[angle for angle, _ in settings], norm_trace=trace,
                )
                points = []
                for step, (angle, gain) in enumerate(settings):
                    direction = angle if gain else "omitted"
                    point = {"direction": direction, "gain": gain}
                    saved = next(p for p in old["points"] if (p["direction"], p["gain"]) == (direction, gain)) if wording == "original" else None
                    for task_index, task in enumerate(TASKS):
                        row = result[task][step]
                        measured = block_readout(row, row["token_probe"]["scores"])
                        if saved is not None:
                            require(same_block_readout(measured, saved[task]),
                                    f"Angle transfer anchor differs for {selection['case_id']}/{background}/{angle}/{gain}/{task}")
                        offset = task_index * len(settings) + step
                        point[task] = {**measured, "source_hit": row["source_hit"],
                                       **{key: round(values[offset], 8) for key, values in trace.items()}}
                    points.append(point)
                panels.append({"wording": wording, "max_coordinate_error": round(error, 8), "points": points})
            cases.append({**selection, "source": source, "target": target, "endpoint": endpoint, "mode": mode, "wordings": panels})
            print(f"Measured frozen angle transfer for {source} / {target}", flush=True)
    return add_published_month_angle_transfer(reference, {
        "reference_sha256": digest(encode(anchor)), "late_blocks": late, "clean_baselines": baseline_panels, "cases": cases,
    })


def build(root, cache, fetch, model_short="qwen05", reference=None, *, extension=None, prompt_reference=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name, revision, digest = MODELS[model_short]
    model_path = root / "models" / model_short
    for filename, expected in {"model.safetensors": digest,
                               **{f: SOURCE_HASHES[f"models/{model_short}/{f}"] for f in
                                  ("config.json", "tokenizer.json", "tokenizer_config.json")}}.items():
        require(file_digest(model_path / filename) == expected, f"Unexpected CPU replay input: {filename}")
    documents = json.loads(TEMPLATES.read(cache, fetch))
    inputs = next(category for category in documents["categories"] if category["name"] == "months")
    if extension in HELD_MONTH_EXTENSIONS:
        inputs = held_month_inputs(inputs)
    calibration = CALIBRATION.read(cache, fetch)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").cpu().eval().requires_grad_(False)
    print(f"Loaded {model_name} on CPU", flush=True)
    blocks = list(range(ceil(0.38 * len(model.model.layers)) - 1, floor(0.92 * len(model.model.layers))))
    concept_ids = [tokenizer.encode(f" {month}", add_special_tokens=False) for month in inputs["args"]]
    require(all(len(ids) == 1 for ids in concept_ids), "Each month must have a single lens token")
    vectors = fit_directions(torch, tokenizer, model, blocks, [ids[0] for ids in concept_ids], calibration)
    if model_short == "smol360" or extension in ("model_grid", "qwen_coordinate_grid", "published_month_components",
                                                "published_month_norm_controls", "published_month_angle_sweep",
                                                "published_month_angle_transfer", *HELD_MONTH_EXTENSIONS):
        vectors = vectors.double()
    if reference is not None:
        require(reference["revision"] == revision and reference["blocks"] == blocks
                and reference["strengths"] == list(DOSES), "Incompatible saved layer reference")
        run_extension = {"layer_cutoffs": replay_layer_cutoffs, "late_doses": replay_late_doses,
                         "prompt_wording": replay_prompt_wording, "four_attributes": replay_four_attributes,
                         "token_probes": replay_token_probes, "block_sweeps": replay_block_sweeps,
                         "fine_block_sweeps": replay_fine_block_sweeps, "block_grid": replay_block_grid,
                         "model_grid": replay_model_grid, "random_control": replay_random_control,
                         "component_controls": replay_component_controls, "coordinate_grid": replay_coordinate_grid,
                         "qwen_coordinate_grid": replay_qwen_coordinate_grid,
                         "held_month_grid": replay_held_month_grid, "held_month_wording": replay_held_month_wording,
                         "held_month_wording_grid": replay_held_month_wording,
                         "held_month_layer_subsets": replay_held_month_layer_subsets,
                         "held_month_final_block_sweep": replay_held_month_final_block_sweep,
                         "held_month_final_block_sites": replay_held_month_final_block_sites,
                         "held_month_coordinate_components": replay_held_month_coordinate_components,
                         "published_month_components": replay_published_month_components,
                         "published_month_norm_controls": replay_published_month_norm_controls,
                         "published_month_angle_sweep": replay_published_month_norm_controls,
                         "published_month_angle_transfer": replay_published_month_angle_transfer}[extension]
        options = {"prompt_reference": prompt_reference} if extension == "held_month_grid" else {}
        if extension == "held_month_wording_grid":
            options = {"strength_grid": True}
        if extension == "published_month_angle_sweep":
            options = {"angle_sweep": True}
        study = run_extension(torch, tokenizer, model, inputs, blocks, vectors, reference, **options)
        return {"schema_version": 1, "studies": [study]}
    formats = dict(PROMPT_PREFIXES)
    if model_short == "smol360":
        formats["reordered_examples"] = REORDERED_PREFIXES
    conditions = {}
    for name, prefixes in formats.items():
        print(f"Scoring prompt format: {name}", flush=True)
        conditions[name] = replay_condition(torch, tokenizer, model, inputs, blocks, vectors, prefixes)
    if model_short == "smol360":
        for name, description in POSITION_CONTROLS.items():
            print(f"Scoring position control: {name}", flush=True)
            conditions[name] = {
                "position_control": description,
                **replay_condition(torch, tokenizer, model, inputs, blocks, vectors, formats["reordered_examples"], name),
            }
    study = {
        "id": MODEL_STUDIES[model_short], "kind": "local_cpu_intervention_replay",
        "title": f"Anthropic month concept swaps on {model_name.split('/')[-1]} across strengths",
        "authors": AUTHORS,
        "attribution_role": "Gurnee et al. authored the original protocol and prompts. These are newly measured local CPU results.",
        "source_url": f"{ARTICLE}#fig-fig-flex-gen-summary",
        "scope": ("Twelve directed month pairs, two released function templates, "
                  + ("two prompt formats, " if model_short == "qwen05" else "three prompt formats, two position controls, ")
                  + "and a thirteen-strength CPU sweep."),
        "sources": {"templates": TEMPLATES.receipt(), "calibration": CALIBRATION.receipt(),
                    "calibration_license": "CC BY-SA 3.0",
                    "estimator": f"{UPSTREAM}/jlens/fitting.py",
                    "model": {"url": f"https://huggingface.co/{model_name}/tree/{revision}", "sha256": digest}},
        "model": model_name, "revision": revision,
        "runtime": {"device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
                    **{package: version(package) for package in ("torch", "transformers")}},
        "protocol": {
            "estimator": f"First 32 WikiText-2 test lines of at least 64 {'Qwen' if model_short == 'qwen05' else 'SmolLM2'} tokens, cut to 64. Sum final pre-norm residual gradients along each month unembedding row over positions 16 through 62, then average over the same input positions and normalize each row.",
            "clamp": "At every query position after each selected decoder block, replace the live coordinates on the unit month vectors with clean + alpha * (exchanged clean - clean). Preserve the perpendicular component.",
            "band": "Proxy for the published 38–92% band. Block indices are zero-based.",
            "scoring": "First greedy answer word, accepting digits for written numbers and Fourth of July or 4th of July for Independence. Decode up to six tokens for a leading article, whitespace, a digit string, or the July alias. The literal next-token flag uses the published surface form, ignoring capitalization and leading whitespace.",
            "prompt_formats": "The worked examples use four other months for numbers and five for holidays. "
                              f"The holiday prefix was selected using clean {'Qwen ' if model_short != 'qwen05' else ''}answers before any intervention on the worked-example prompts. "
                              "The intervention covers tokens overlapping the original query. The fitted directions and strengths are identical across formats.",
            **({"reordered_examples": "Switch the order of August and November in the number examples. This order was selected on clean SmolLM2 answers. The holiday prefix is identical."}
               if model_short == "smol360" else {}),
            **({"clamp_precision": "Float64 projection and subtraction, cast back to the model's float32 before the next block."}
               if model_short == "smol360" else {}),
            **({"position_controls": "Use the reordered examples, fitted vectors, block band, and strengths from the all-query replay. Change only the token positions where the intervention is applied."}
               if model_short == "smol360" else {}),
            "transition": "A lower positive dose hits the holiday. A higher dose on the same directed pair hits the number and misses the holiday. The gain and retention lists distinguish whether the lower dose already hit the number.",
        },
        "blocks": blocks, "strengths": DOSES,
        "concept_token_ids": dict(zip(inputs["args"], [ids[0] for ids in concept_ids], strict=True)),
        "conditions": conditions,
    }
    if model_short == "smol360":
        study["position_comparison"] = position_comparison(conditions)
    return {"schema_version": 1, "studies": [study]}


def merge_replay(pack, incoming):
    require(pack["schema_version"] == incoming["schema_version"] == 1, "Unexpected month replay schema")
    studies = {}
    for collection in (pack, incoming):
        rows = {study["id"]: study for study in collection["studies"]}
        require(len(rows) == len(collection["studies"]) and rows.keys() <= set(MODEL_STUDIES.values()),
                "Unexpected studies in the month replay pack")
        for key, row in rows.items():
            previous = studies.get(key, {})
            if "layer_cutoff_comparison" in previous and "layer_cutoff_comparison" not in row:
                require(previous["conditions"]["only_final_token"] == row["conditions"]["only_final_token"],
                        "The archived layer cutoffs require the same full-band final-token control")
                row = add_layer_cutoffs(row, {name: previous["conditions"][name] for name in LAYER_CUTOFFS})
            if "late_doses" in previous.get("protocol", {}) and "late_doses" not in row["protocol"]:
                for name in ("only_final_token", "final_token_through_80pct"):
                    require(previous["conditions"][name] == row["conditions"][name],
                            "The archived late-dose sweeps require the same endpoint controls")
                row = add_late_doses(row, {name: previous["conditions"][name] for name in LATE_DOSE_CONDITIONS})
            if "prompt_wording" in previous.get("protocol", {}) and "prompt_wording" not in row["protocol"]:
                require(previous["conditions"][WORDING_REFERENCE] == row["conditions"][WORDING_REFERENCE],
                        "The archived wording sweeps require the same original-prompt reference")
                row = add_prompt_wording(row, {name: previous["conditions"][name] for name in WORDING_TEMPLATES})
            if "four_attributes" in row or "four_attributes" in previous:
                row = add_four_attributes(row, row.get("four_attributes", previous.get("four_attributes")))
            if "token_probes" in row or "token_probes" in previous:
                row = add_token_probes(row, row.get("token_probes", previous.get("token_probes")))
            if "block_sweeps" in row or "block_sweeps" in previous:
                row = add_block_sweeps(row, row.get("block_sweeps", previous.get("block_sweeps")))
            if "fine_block_sweeps" in row or "fine_block_sweeps" in previous:
                row = add_fine_block_sweeps(row, row.get("fine_block_sweeps", previous.get("fine_block_sweeps")))
            if "block_grid" in row or "block_grid" in previous:
                row = add_block_grid(row, row.get("block_grid", previous.get("block_grid")))
            if "model_grid" in row or "model_grid" in previous:
                row = add_model_grid(row, row.get("model_grid", previous.get("model_grid")))
            if "random_control" in row or "random_control" in previous:
                row = add_random_control(row, row.get("random_control", previous.get("random_control")))
            if "component_controls" in row or "component_controls" in previous:
                row = add_component_controls(row, row.get("component_controls", previous.get("component_controls")))
            if "coordinate_grid" in row or "coordinate_grid" in previous:
                row = add_coordinate_grid(row, row.get("coordinate_grid", previous.get("coordinate_grid")))
            if "qwen_coordinate_grid" in row or "qwen_coordinate_grid" in previous:
                row = add_qwen_coordinate_grid(row, row.get("qwen_coordinate_grid", previous.get("qwen_coordinate_grid")))
            if "held_month_grid" in row or "held_month_grid" in previous:
                row = add_held_month_grid(row, row.get("held_month_grid", previous.get("held_month_grid")))
            if "held_month_wording" in row or "held_month_wording" in previous:
                row = add_held_month_wording(row, row.get("held_month_wording", previous.get("held_month_wording")))
            if "held_month_wording_grid" in row or "held_month_wording_grid" in previous:
                row = add_held_month_wording_grid(row, row.get("held_month_wording_grid", previous.get("held_month_wording_grid")))
            if "held_month_layer_subsets" in row or "held_month_layer_subsets" in previous:
                row = add_held_month_layer_subsets(row, row.get("held_month_layer_subsets", previous.get("held_month_layer_subsets")))
            if "held_month_final_block_sweep" in row or "held_month_final_block_sweep" in previous:
                row = add_held_month_final_block_sweep(row, row.get("held_month_final_block_sweep", previous.get("held_month_final_block_sweep")))
            if "held_month_final_block_sites" in row or "held_month_final_block_sites" in previous:
                row = add_held_month_final_block_sites(row, row.get("held_month_final_block_sites", previous.get("held_month_final_block_sites")))
            if "held_month_coordinate_components" in row or "held_month_coordinate_components" in previous:
                row = add_held_month_coordinate_components(
                    row, row.get("held_month_coordinate_components", previous.get("held_month_coordinate_components")),
                )
            if "published_month_components" in row or "published_month_components" in previous:
                row = add_published_month_components(row, row.get("published_month_components", previous.get("published_month_components")))
            if "published_month_norm_controls" in row or "published_month_norm_controls" in previous:
                row = add_published_month_norm_controls(
                    row, row.get("published_month_norm_controls", previous.get("published_month_norm_controls")),
                )
            if "published_month_angle_sweep" in row or "published_month_angle_sweep" in previous:
                row = add_published_month_angle_sweep(
                    row, row.get("published_month_angle_sweep", previous.get("published_month_angle_sweep")),
                )
            if "published_month_angle_transfer" in row or "published_month_angle_transfer" in previous:
                row = add_published_month_angle_transfer(
                    row, row.get("published_month_angle_transfer", previous.get("published_month_angle_transfer")),
                )
            studies[key] = row
    return {"schema_version": 1, "studies": [studies[key] for key in MODEL_STUDIES.values() if key in studies]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-dir", type=Path, required=True, help="Directory prepared by month-swap fetch-models.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(MODEL_STUDIES), default="qwen05")
    extensions = parser.add_mutually_exclusive_group()
    extensions.add_argument("--layer-cutoffs", dest="extension", action="store_const", const="layer_cutoffs",
                        help="Add the SmolLM2 layer cutoff controls to an existing replay pack.")
    extensions.add_argument("--late-doses", dest="extension", action="store_const", const="late_doses",
                            help="Add the SmolLM2 late-block dose sweeps to a replay with layer controls.")
    extensions.add_argument("--prompt-wording", dest="extension", action="store_const", const="prompt_wording",
                            help="Add the SmolLM2 prompt-wording sweeps to a replay with late-block doses.")
    extensions.add_argument("--four-attributes", dest="extension", action="store_const", const="four_attributes",
                            help="Add season and next-month readouts to the archived SmolLM2 number and holiday sweep.")
    extensions.add_argument("--token-probes", dest="extension", action="store_const", const="token_probes",
                            help="Measure first-token scores for both archived SmolLM2 late-strength sweeps.")
    extensions.add_argument("--block-sweeps", dest="extension", action="store_const", const="block_sweeps",
                            help="Sweep each SmolLM2 late block with the other late blocks off or at strength 2.")
    extensions.add_argument("--fine-block-sweeps", dest="extension", action="store_const", const="fine_block_sweeps",
                            help="Measure the narrower block 28 strength sweep across three archived wordings.")
    extensions.add_argument("--block-grid", dest="extension", action="store_const", const="block_grid",
                            help="Map the independent strengths of blocks 27 and 28 in the SmolLM2 replay.")
    extensions.add_argument("--model-grid", dest="extension", action="store_const", const="model_grid",
                            help="Measure the matched Qwen grid on the two last blocks of its edited band.")
    extensions.add_argument("--random-control", dest="extension", action="store_const", const="random_control",
                            help="Replay four norm-matched random controls for the fitted SmolLM2 intervention.")
    extensions.add_argument("--component-controls", dest="extension", action="store_const", const="component_controls",
                            help="Measure each late coordinate separately and a hold-clean control.")
    extensions.add_argument("--coordinate-grid", dest="extension", action="store_const", const="coordinate_grid",
                            help="Measure independent source and target coordinate strengths on the late blocks.")
    extensions.add_argument("--qwen-coordinate-grid", dest="extension", action="store_const", const="qwen_coordinate_grid",
                            help="Measure the matched independent-coordinate grid on Qwen2.5-0.5B.")
    extensions.add_argument("--held-month-grid", dest="extension", action="store_const", const="held_month_grid",
                            help="Test the fixed coordinate-strength grid on four additional months.")
    extensions.add_argument("--held-month-wording", dest="extension", action="store_const", const="held_month_wording",
                            help="Test both archived November/December strength contrasts across fixed query paraphrases.")
    extensions.add_argument("--held-month-wording-grid", dest="extension", action="store_const", const="held_month_wording_grid",
                            help="Map the strength neighborhood around 2 / 2 for the shared clean query wordings.")
    extensions.add_argument("--held-month-layer-subsets", dest="extension", action="store_const", const="held_month_layer_subsets",
                            help="Test both fixed-contrast strengths in every subset of the four late blocks.")
    extensions.add_argument("--held-month-final-block-sweep", dest="extension", action="store_const", const="held_month_final_block_sweep",
                            help="Find the final edited block transition on all eight backgrounds at fixed contrast.")
    extensions.add_argument("--held-month-final-block-sites", dest="extension", action="store_const", const="held_month_final_block_sites",
                            help="Compare month and final token editing at the last edited block while earlier edits stay fixed.")
    extensions.add_argument("--held-month-coordinate-components", dest="extension", action="store_const",
                            const="held_month_coordinate_components", help="Separate the shared coordinate shift from the gap update.")
    extensions.add_argument("--published-month-components", dest="extension", action="store_const",
                            const="published_month_components", help="Test the separate coordinate updates on the published month panel.")
    extensions.add_argument("--published-month-norm-controls", dest="extension", action="store_const",
                            const="published_month_norm_controls", help="Compare fitted component edits with norm-matched rotations.")
    extensions.add_argument("--published-month-angle-sweep", dest="extension", action="store_const",
                            const="published_month_angle_sweep", help="Measure the six fitted-plane angle circles at two gains.")
    extensions.add_argument("--published-month-angle-transfer", dest="extension", action="store_const",
                            const="published_month_angle_transfer", help="Test recovery angles chosen before rewording the questions.")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    try:
        existing = json.loads(args.output.read_bytes()) if args.output.exists() else None
        reference = None
        prompt_reference = None
        if args.extension:
            extension_model = "qwen05" if args.extension in ("model_grid", "qwen_coordinate_grid") else "smol360"
            if args.extension in (*HELD_MONTH_EXTENSIONS, "published_month_components", "published_month_norm_controls",
                                  "published_month_angle_sweep", "published_month_angle_transfer"):
                extension_model = args.model
            require(args.model == extension_model and existing is not None,
                    f"This replay extension requires --model {extension_model} and an existing replay pack")
            reference = next((study for study in existing["studies"] if study["id"] == MODEL_STUDIES[args.model]), None)
            require(reference is not None, "The base replay must be recorded before adding controls")
            require(args.extension != "held_month_wording" or "held_month_grid" in reference,
                    "The wording replay requires the archived held-out month grid")
            require(args.extension != "held_month_wording_grid" or "held_month_wording" in reference,
                    "The strength grid requires the archived wording replay for this model")
            require(args.extension != "held_month_layer_subsets" or "held_month_wording_grid" in reference,
                    "The layer subsets require the archived strength grid for this model")
            require(args.extension != "held_month_final_block_sweep" or "held_month_layer_subsets" in reference,
                    "The final edited block sweep requires the archived layer assignments")
            require(args.extension != "held_month_final_block_sites" or "held_month_final_block_sweep" in reference,
                    "The token-site replay requires the archived final-block sweep")
            require(args.extension != "held_month_coordinate_components" or "held_month_final_block_sites" in reference,
                    "The coordinate component replay requires the archived final-block site controls")
            require(args.extension != "published_month_norm_controls" or "published_month_components" in reference,
                    "The norm control replay requires the published month components")
            require(args.extension != "published_month_angle_sweep" or "published_month_norm_controls" in reference,
                    "The angle sweep requires the archived norm controls")
            require(args.extension != "published_month_angle_transfer" or "published_month_angle_sweep" in reference,
                    "Angle transfer requires the archived angle sweep")
            if args.extension == "held_month_grid" and args.model == "qwen05":
                smol = next((study for study in existing["studies"] if study["id"] == MODEL_STUDIES["smol360"]), {})
                prompt_reference = smol.get("held_month_grid")
                require(prompt_reference is not None, "The Qwen held-out grid requires the frozen SmolLM2 prompts")
            require(args.extension != "late_doses" or "layer_cutoff_comparison" in reference,
                    "Late-dose curves require the archived layer cutoff controls")
            require(args.extension not in ("prompt_wording", "four_attributes", "block_sweeps", "random_control")
                    or WORDING_REFERENCE in reference["conditions"],
                    "This extension requires the archived original late-dose curve")
            require(args.extension != "token_probes" or LATE_DOSE_CONDITIONS.keys() <= reference["conditions"].keys(),
                    "Token probes require both archived late-strength sweeps")
            require(args.extension != "fine_block_sweeps" or ("block_sweeps" in reference
                    and {WORDING_REFERENCE, *WORDING_TEMPLATES} <= reference["conditions"].keys()),
                    "Fine block sweeps require the coarse controls and all three archived wordings")
            require(args.extension != "block_grid" or "fine_block_sweeps" in reference,
                    "The two-block grid requires the archived fine block 28 sweeps")
            require(args.extension != "component_controls" or WORDING_REFERENCE in reference.get("token_probes", {}),
                    "Component controls require the archived fitted early-2 answers and token probes")
            require(args.extension != "coordinate_grid" or ("component_controls" in reference
                    and {WORDING_REFERENCE, *WORDING_TEMPLATES} <= reference["conditions"].keys()),
                    "The coordinate grid requires the one-coordinate controls and three archived wordings")
            require(args.extension != "qwen_coordinate_grid" or "model_grid" in reference,
                    "The Qwen coordinate grid requires the archived uniform-strength control")
        pack = build(args.scratch_dir, args.cache_dir, args.fetch, args.model, reference, extension=args.extension,
                     prompt_reference=prompt_reference)
        if existing:
            pack = merge_replay(existing, pack)
        raw = encode(pack)
        atomic_write(args.output, raw)
        print(f"Wrote {args.output} ({len(raw):,} bytes)")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
