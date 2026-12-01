"""Recheck a measured first-order control on cross-model factual swaps."""

from collections import Counter
import gzip
import json
from math import exp, fsum, isclose, isfinite, sqrt
import struct

from .sources import digest, require


ARMS = ("full", "answer_gradient", "answer_orthogonal", "random_orthogonal")
SIDES = ("donor", "recipient")
FIELDS = ("clean", *ARMS, "donor_logprob_gradient", "recipient_logprob_gradient")


def load_fact_control(data_dir):
    receipts = json.loads((data_dir / "checksums.json").read_bytes())
    name = "fact-control.json"
    raw = (data_dir / name).read_bytes()
    require(digest(raw) == receipts[name], f"Unexpected bytes: {name}")
    pack = json.loads(raw)
    layout = pack["vectors"]
    require(pack["schema_version"] == 1 and layout["file"] == "fact-control.f32.gz"
            and layout["encoding"] == "gzip/float32-le" and tuple(layout["fields"]) == FIELDS,
            "Unexpected factual control encoding")
    blob = (data_dir / layout["file"]).read_bytes()
    require(digest(blob) == layout["sha256"] == receipts[layout["file"]], "Factual control vector hash differs")
    raw = gzip.decompress(blob)
    require(layout["width"] == 960 and layout["row_count"] == len(pack["cases"])
            and len(raw) == len(pack["cases"]) * len(FIELDS) * layout["width"] * 4,
            "Unexpected factual control dimensions")
    return pack, raw


def length(values):
    return sqrt(fsum(value * value for value in values))


def vector_checks(record, vectors):
    clean = vectors["clean"]
    edits = {name: tuple(value - base for value, base in zip(vectors[name], clean, strict=True)) for name in ARMS}
    norms = {name: length(edit) for name, edit in edits.items()}
    require(norms["full"] > 0 and norms["answer_orthogonal"] > 0, "Expected nonzero factual swap displacement")
    residual = length(a + b - whole for a, b, whole in zip(
        edits["answer_gradient"], edits["answer_orthogonal"], edits["full"], strict=True,
    ))
    reconstruction = residual / norms["full"]
    norm_error = abs(norms["answer_orthogonal"] - norms["random_orthogonal"]) / norms["answer_orthogonal"]
    require(reconstruction < 2e-6 and norm_error < 2e-6, f"Vector decomposition or matched norm differs: {record['id']}")
    first_order = {}
    for name, delta in edits.items():
        first_order[name] = {}
        for side in SIDES:
            gradient = vectors[f"{side}_logprob_gradient"]
            effect = fsum(g * d for g, d in zip(gradient, delta, strict=True))
            require(isfinite(effect) and isclose(effect, record["first_order_logprob_delta"][name][side],
                                                rel_tol=1e-8, abs_tol=1e-11),
                    f"First-order prediction differs: {record['id']}/{name}/{side}")
            first_order[name][side] = effect
    return reconstruction, norm_error, first_order


def audit_fact_control(data_dir, case_id=None):
    pack, raw = load_fact_control(data_dir)
    width = pack["vectors"]["width"]
    count, retained = Counter(dict.fromkeys(ARMS, 0)), Counter(dict.fromkeys(ARMS, 0))
    overlap = Counter(dict.fromkeys(("both", "projection_only", "remainder_only", "neither"), 0))
    max_reconstruction = max_norm_error = 0.0
    max_null = dict.fromkeys(("answer_orthogonal", "random_orthogonal"), 0.0)
    selected = None
    remainder_hits_beating_full_probability = 0
    wanted = case_id or "qwen05_to_smol360:76"
    seen = set()
    for index, record in enumerate(pack["cases"]):
        identifier = record["id"]
        require(record["vector_row"] == index and identifier not in seen, "Unexpected factual-control case order")
        seen.add(identifier)
        vectors = {name: struct.unpack_from(f"<{width}f", raw, (index * len(FIELDS) + field) * width * 4)
                   for field, name in enumerate(FIELDS)}
        reconstruction, norm_error, first_order = vector_checks(record, vectors)
        max_reconstruction = max(max_reconstruction, reconstruction)
        max_norm_error = max(max_norm_error, norm_error)
        for name in max_null:
            max_null[name] = max(max_null[name], *(abs(value) for value in first_order[name].values()))
        hits = {name: record["runs"][name]["donor_hit"] for name in ARMS}
        count.update({name: int(hit) for name, hit in hits.items()})
        donor_logprob = {name: record["runs"][name]["first_token_logprobs"]["donor"]
                         for name in ("full", "answer_orthogonal")}
        remainder_hits_beating_full_probability += (
            hits["answer_orthogonal"] and donor_logprob["answer_orthogonal"] > donor_logprob["full"]
        )
        if hits["full"]:
            retained.update({name: int(hit) for name, hit in hits.items()})
            pair = (hits["answer_gradient"], hits["answer_orthogonal"])
            category = {(True, True): "both", (True, False): "projection_only",
                        (False, True): "remainder_only", (False, False): "neither"}[pair]
            overlap[category] += 1
        if identifier == wanted:
            selected = {**record, "recomputed_first_order": first_order,
                        "donor_first_token_probability": {
                            "clean": exp(record["clean_first_token_logprobs"]["donor"]),
                            **{name: exp(record["runs"][name]["first_token_logprobs"]["donor"]) for name in ARMS},
                        }}
    require(selected is not None, f"Unknown factual swap: {wanted}")
    return {
        "case_count": len(seen), "donor_hits": count, "retained_full_hits": retained,
        "component_overlap_on_full_hits": overlap, "worst_relative_reconstruction_error": max_reconstruction,
        "worst_relative_norm_error": max_norm_error, "max_abs_first_order_logprob_delta": max_null,
        "remainder_hits_beating_full_donor_probability": remainder_hits_beating_full_probability,
        "example": selected, "originating_experiment": pack["originating_experiment"],
        "related_controls": pack["related_controls"], "models": pack["models"],
    }
