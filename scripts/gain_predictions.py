"""Predict half-gain token contrasts from omission and four full-gain angles."""

import argparse
from collections import defaultdict
from math import cos, isclose, isfinite, radians, sin, sqrt

from angle_controls import ROOT, TASKS, cardinal_fit
from month_swap.replay import PUBLISHED_MONTH_ANGLES, same_block_readout
from month_swap.report import indexed, load, validate_norm
from month_swap.sources import digest, encode, require
from reader_tables import render


HALF, FULL = 0.5, 1.0
CARDINALS = (0, 90, 180, 270)
OMISSION = ("omitted", 0)
MARGIN = "month_minus_answer_logit"
NORM_FIELDS = ("fitted_norm", "applied_norm", "applied_plane_norm")
CURVE = ("model", "swap", "background_mask", "question")


def matched_panels(study):
    sweep = study["published_month_angle_sweep"]
    controls = study["published_month_norm_controls"]
    require(sweep["reference_sha256"] == digest(encode(controls))
            and sweep["late_blocks"] == controls["late_blocks"], "Angle sweep provenance differs")
    allowed = {OMISSION} | {(a, g) for a in PUBLISHED_MONTH_ANGLES for g in (HALF, FULL)}
    anchor_directions = {"omitted": "omitted", 0: "fitted", 90: "in_plane_positive", 270: "in_plane_negative"}
    control_cases = {case["id"]: case for case in controls["cases"]}
    seen = set()
    for case in sweep["cases"]:
        control = control_cases[case["id"]]
        require(all(case[field] == control[field] for field in ("source", "target", "endpoint", "mode")),
                f"Context metadata differs for {case['id']}")
        control_contexts = {ctx["background_mask"]: ctx for ctx in control["contexts"]}
        for context in case["contexts"]:
            mask = context["background_mask"]
            key = (case["id"], mask)
            require(key not in seen, f"Duplicate sweep for {key}")
            seen.add(key)
            panel = indexed(context)
            anchor = indexed(control_contexts[mask])
            require(panel.keys() == allowed, f"Incomplete angle sweep for {key}")
            for (angle, gain), point in panel.items():
                if angle in anchor_directions:
                    archived = anchor[anchor_directions[angle], gain]
                    for task in TASKS:
                        readout = {name: point[task][name] for name in (
                            "greedy_text", "target_hit", "target_answer_rank", "target_month_rank", MARGIN)}
                        require(same_block_readout(readout, archived[task]), f"Archived readout differs for {key}")
                if gain:
                    validate_norm(point, panel[0, gain], angle)
                for task in TASKS:
                    require(isfinite(point[task][MARGIN]), f"Non-finite score for {key}")
                    if not gain:
                        require(all(point[task][field] == 0 for field in NORM_FIELDS),
                                f"Nonzero omission for {key}")
            for angle in PUBLISHED_MONTH_ANGLES:
                for task in TASKS:
                    for field in NORM_FIELDS:
                        full = panel[angle, FULL][task][field]
                        half = panel[angle, HALF][task][field]
                        require(full > 0 and isclose(half, full * HALF, rel_tol=2e-5, abs_tol=2e-5),
                                f"Half-gain norm mismatch for {key}, {task}, {angle} degrees")
            yield case, mask, panel
    require(seen == {(case_id, ctx["background_mask"]) for case_id, case in control_cases.items()
                     for ctx in case["contexts"]}, "Sweep and control contexts differ")


def prediction_rows(studies):
    for study in studies:
        for case, mask, panel in matched_panels(study):
            for task in TASKS:
                omitted = panel[OMISSION][task][MARGIN]
                center, x, y = cardinal_fit({a: panel[a, FULL][task][MARGIN] for a in CARDINALS})
                for angle in PUBLISHED_MONTH_ANGLES:
                    theta = radians(angle)
                    predicted = omitted + HALF * (x * cos(theta) + y * sin(theta))
                    yield {
                        "model": study["model"], "swap": case["id"], "background_mask": mask,
                        "component": case["mode"], "endpoint": case["endpoint"], "wording": "original",
                        "question": task, "angle_deg": angle, "train_gain": FULL, "test_gain": HALF,
                        "omission_logit_contrast": omitted, "full_cardinal_center": center,
                        "full_cardinal_cos": x, "full_cardinal_sin": y,
                        "observed_half_logit_contrast": panel[angle, HALF][task][MARGIN],
                        "predicted_half_logit_contrast": round(predicted, 9),
                    }


def error_summary(rows):
    actual = [r["observed_half_logit_contrast"] for r in rows]
    errors = [abs(r["predicted_half_logit_contrast"] - y) for r, y in zip(rows, actual, strict=True)]
    sse = sum(e ** 2 for e in errors)
    baseline = sum((r["omission_logit_contrast"] - y) ** 2 for r, y in zip(rows, actual, strict=True))
    return sse, baseline, sqrt(sse / len(rows)), max(errors), max(actual) - min(actual)


def report(rows):
    curves = defaultdict(list)
    for row in rows:
        curves[tuple(row[field] for field in CURVE)].append(row)
    for label in (*TASKS, "pooled"):
        selected = rows if label == "pooled" else [r for r in rows if r["question"] == label]
        sse, baseline, rmse, worst, _ = error_summary(selected)
        print(f"{label}: held-out n={len(selected)}, SSE {sse:.6f} vs omission {baseline:.6f}, "
              f"reduction {1 - sse / baseline:.2%}, RMSE {rmse:.6f}, max error {worst:.6f}")
    print("Per curve (SSE, omission SSE, RMSE, max absolute error, observed range)")
    for key, curve in curves.items():
        print(f"{' / '.join(map(str, key))}: " + ", ".join(f"{value:.6f}" for value in error_summary(curve)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated CSV with the saved copy.")
    args = parser.parse_args()
    _, studies = load(ROOT / "data")
    rows = list(prediction_rows(studies))
    path = ROOT / "results" / "gain-predictions.csv"
    contents = render(rows)
    if args.check:
        if not path.is_file() or path.read_bytes() != contents:
            parser.exit(1, f"Stale gain prediction table: {path.name}\n")
    else:
        path.write_bytes(contents)
    report(rows)


if __name__ == "__main__":
    main()
