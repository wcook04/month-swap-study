"""Rebuild the measurement panels used for the paper's angle result."""

from math import isclose

from .replay import MODEL_STUDIES, TASKS, build, same_block_readout
from .sources import atomic_write, encode, require


TRANSFER = "published_month_angle_transfer"
SWEEP = "published_month_angle_sweep"
READOUT_KEYS = ("greedy_text", "target_hit", "target_answer_rank", "target_month_rank", "month_minus_answer_logit")


def compare_panel(expected, current, label):
    """Require the archived conditions and readouts to agree, allowing logit rounding drift."""
    metadata = {"cases", "reference_sha256"}
    require({k: v for k, v in expected.items() if k not in metadata}
            == {k: v for k, v in current.items() if k not in metadata},
            f"Panel inputs differ: {label}")

    def compare_rows(left, right, context):
        for a, b in zip(left, right, strict=True):
            key = (a["direction"], a["gain"])
            require(key == (b["direction"], b["gain"]), f"Measurement conditions differ: {context}")
            for task in TASKS:
                require(same_block_readout({field: b[task][field] for field in READOUT_KEYS}, a[task]),
                        f"Readout differs: {context}, {key}, {task}")
                require(all(isclose(a[task][field], b[task][field], abs_tol=2e-5, rel_tol=2e-5)
                            for field in ("applied_norm", "applied_plane_norm")),
                        f"Applied displacement differs: {context}, {key}, {task}")
        return len(left)

    count = 0
    axis = "wordings" if label == TRANSFER else "contexts"
    for left, right in zip(expected["cases"], current["cases"], strict=True):
        require({k: v for k, v in left.items() if k != axis} == {k: v for k, v in right.items() if k != axis},
                f"Case settings differ: {label}")
        case_id = left.get("id", left.get("case_id"))
        for a, b in zip(left[axis], right[axis], strict=True):
            site = "wording" if axis == "wordings" else "background_mask"
            require(a[site] == b[site], f"Comparison differs: {case_id}")
            count += compare_rows(a["points"], b["points"], f"{case_id}, {a[site]}")
    return count


def reproduce(studies, scratch, cache, fetch, model, output, *, refit_angles):
    """Rerun the held-wording test on a frozen archive, optionally rebuilding its discovery panel."""
    require(not output.exists(), f"Replay output already exists: {output}")
    selection = MODEL_STUDIES if model == "all" else {model: MODEL_STUDIES[model]}
    archived = {study["id"]: study for study in studies}
    measured = dict(archived)
    results = []
    for short, study_id in selection.items():
        original = reference = archived[study_id]
        panels = {}
        if refit_angles:
            pack = build(scratch, cache, fetch, short, reference, extension=SWEEP)
            reference, = pack["studies"]
            panels["discovery"] = compare_panel(original[SWEEP], reference[SWEEP], SWEEP)
        pack = build(scratch, cache, fetch, short, reference, extension=TRANSFER)
        study, = pack["studies"]
        panels["wording_transfer"] = compare_panel(original[TRANSFER], study[TRANSFER], TRANSFER)
        measured[study_id] = study
        results.append((short, panels, encode(study) == encode(original)))
    atomic_write(output, encode({"schema_version": 1, "studies": list(measured.values())}))
    return results
