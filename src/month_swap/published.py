"""Rebuild the released cross-attribute counts from two Anthropic figures."""

from collections import Counter
from itertools import permutations
import json

from .sources import APPENDIX, ARTICLE, AUTHORS, FIGURE, require

STUDY_ID = "anthropic-workspace-swap-coherence"

def changed_counts(before, after, total):
    """Bounds on gains and losses with fixed marginal success counts."""
    return {
        "gains": {"min": max(0, after - before), "max": min(after, total - before)},
        "losses": {"min": max(0, before - after), "max": min(before, total - after)},
    }


def forced_tradeoffs(functions, hits, pair_indexes):
    overlaps = []
    for gain, loss in permutations(functions, 2):
        can_gain = pair_indexes - hits[gain["function"]]
        can_lose = hits[loss["function"]]
        lower = max(0, gain["gains"]["min"] + loss["losses"]["min"] - len(can_gain | can_lose))
        if lower:
            overlaps.append({
                "gains_function": gain["function"], "loses_function": loss["function"],
                "same_pair_count": {
                    "min": lower,
                    "max": min(gain["gains"]["max"], loss["losses"]["max"], len(can_gain & can_lose)),
                },
            })
    return overlaps


def analyze_category(category, figure):
    arguments = category["args"]
    require(len(arguments) == len(set(arguments)) == 4 and len(category["funcs"]) == 4,
            "Expected four workspace swap arguments and four functions")
    indexes = list(permutations(range(len(arguments)), 2))
    pairs = {(i, j): {"source": arguments[i], "target": arguments[j], "functions": []} for i, j in indexes}
    functions, hits = [], {}
    for function in category["funcs"]:
        name, grid = function["name"], function["cells"]
        require(name not in hits and len(grid) == len(arguments)
                and all(len(row) == len(arguments) for row in grid), "Unexpected workspace trial grid")
        require(set(function["answers"]) == set(arguments) and all(grid[i][i]["diag"] is True for i in range(len(grid))),
                "Missing clean baseline in workspace grid")
        hit_set = set()
        for i, j in indexes:
            trial = grid[i][j]
            rank = trial["rk"]
            require(type(rank) is int and rank > 0 and trial["t"], "Invalid workspace trial rank")
            pairs[i, j]["functions"].append({
                "function": name, "expected_answer": function["answers"][arguments[j]],
                "clean_top_token": grid[i][i]["t"], "alpha1_top_token": trial["t"], "alpha1_target_rank": rank,
            })
            if rank == 1:
                hit_set.add((i, j))
        hits[name] = hit_set
        aggregate = figure[category["name"], name]
        require(aggregate["n"] == len(indexes) and len(hit_set) == function["nHit"] == aggregate["hit1"],
                f"Workspace figures disagree for {category['name']}/{name}")
        require(type(aggregate["hit2"]) is int and 0 <= aggregate["hit2"] <= len(indexes),
                "Invalid double-strength hit count")
        functions.append({
            "function": name, "pair_count": len(indexes),
            "alpha1_hits": aggregate["hit1"], "alpha2_hits": aggregate["hit2"],
            **changed_counts(aggregate["hit1"], aggregate["hit2"], len(indexes)),
        })
    initial_sum = sum(item["alpha1_hits"] for item in functions)
    doubled_sum = sum(item["alpha2_hits"] for item in functions)
    require(initial_sum == category["nHit"], "Unexpected workspace category total")
    for (i, j), record in pairs.items():
        record["alpha1_functions_hit"] = sum((i, j) in hit_set for hit_set in hits.values())
    initial_complete = sum(pair["alpha1_functions_hit"] == len(functions) for pair in pairs.values())
    doubled_complete = {
        "min": max(0, doubled_sum - (len(functions) - 1) * len(indexes)),
        "max": min(item["alpha2_hits"] for item in functions),
    }
    return {
        "id": category["name"], "arguments": arguments, "pair_count": len(indexes),
        "alpha1_hits": initial_sum, "alpha2_hits": doubled_sum, "functions": functions,
        "alpha1_function_count_histogram": dict(sorted(Counter(p["alpha1_functions_hit"] for p in pairs.values()).items())),
        "complete_directions": {
            "alpha1": initial_complete, "alpha2_bounds": doubled_complete,
            "at_least_this_many_alpha1_complete_pairs_lose_a_function": max(0, initial_complete - doubled_complete["max"]),
        },
        "forced_same_direction_tradeoffs": forced_tradeoffs(functions, hits, set(indexes)),
        "alpha1_pairs": list(pairs.values()),
    }


def analyze(appendix, figure):
    summaries = {(row["cat"], row["func"]): row for row in figure["funcs"]}
    require(len(summaries) == len(figure["funcs"]) == 16 and len(appendix["cats"]) == 4, "Incomplete workspace figures")
    categories = [analyze_category(raw, summaries) for raw in appendix["cats"]]
    total = sum(len(category["functions"]) * category["pair_count"] for category in categories)
    a1, a2 = (sum(category[f"alpha{alpha}_hits"] for category in categories) for alpha in (1, 2))
    require((total, a1, a2) == (192, 76, 101), "Workspace totals disagree with the reported experiment")
    return {"schema_version": 1, "studies": [{
        "id": STUDY_ID, "kind": "published_coordinate_swaps_with_derived_bounds",
        "title": "Cross-attribute tradeoffs in stronger Jacobian lens swaps",
        "authors": AUTHORS,
        "publisher": "Anthropic", "source_url": f"{ARTICLE}#fig-fig-flex-gen-summary",
        "paper_url": "https://arxiv.org/abs/2607.15495",
        "scope": "The public Figures 19 and 68 for the four-category flexible generalization experiment and a bounded comparison across swap strengths.",
        "sources": {"figure_19": FIGURE.receipt(), "figure_68": APPENDIX.receipt()},
        "method": {
            "trials": "Each direction uses the same source and target arguments on four separate function templates. A hit means the expected target token is ranked first.",
            "data_availability": "Figure 68 gives each direction and target rank at alpha 1. Figure 19 gives per-function hit counts at both strengths. Alpha 2 direction-level results are unavailable in these assets.",
            "same_direction_bounds": "For a gaining function, a gain can only occur on an alpha-1 miss. For a losing function, a loss can only occur on an alpha-1 hit. Subtract the size of the union of their eligible directions from the combined minimum gains and losses for a lower bound on overlap.",
            "complete_direction_bounds": "The number of alpha-2 directions hitting all four functions cannot exceed the smallest per-function hit count. Its lower bound is the sum of the four hit counts minus three times the number of directions, floored at zero.",
            "coordinate_contrast": "For one application to projected coordinates, a scaled update towards their exchange multiplies the source-minus-target coordinate by 1 - 2*alpha. The alpha-2 update reverses and triples that contrast. This formula describes one application, with no assumptions about the coordinates reached at later layers.",
        },
        "coordinate_contrast_multipliers": {"alpha1": -1, "alpha2": -3},
        "published_counts": {"trials_per_strength": total, "alpha1_hits": a1, "alpha2_hits": a2},
        "minimum_function_losses": sum(f["losses"]["min"] for row in categories for f in row["functions"]),
        "minimum_function_gains": sum(f["gains"]["min"] for row in categories for f in row["functions"]),
        "categories": categories,
    }]}



def rebuild(cache, fetch):
    return analyze(json.loads(APPENDIX.read(cache, fetch)), json.loads(FIGURE.read(cache, fetch)))
