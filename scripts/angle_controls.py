"""Recompute matched controls and cross-angle logit predictions from the released measurements."""

import argparse
from collections import Counter
from math import cos, radians, sin
from pathlib import Path
from statistics import mean

from month_swap.replay import PUBLISHED_COMPONENT_GAINS, PUBLISHED_MONTH_ANGLES, PUBLISHED_ANGLE_WORDINGS
from month_swap.report import both, indexed, load
from reader_tables import render


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("number", "holiday")
OUTCOMES = {(True, True): "both", (True, False): "number_only",
            (False, True): "holiday_only", (False, False): "neither"}


def outcome(point):
    return OUTCOMES[tuple(point[task]["target_hit"] for task in TASKS)]


def transfer_outcomes(case, gain):
    outcomes = {}
    for name in PUBLISHED_ANGLE_WORDINGS[1:]:
        panel = indexed(next(w for w in case["wordings"] if w["wording"] == name)) if case else {}
        arms = {"omitted": ("omitted", 0), "fitted": (0, gain),
                "chosen": (case["frozen_angle"], gain) if case else None,
                "mirror": (case["mirror_angle"], gain) if case else None}
        outcomes.update({f"{name}_{arm}": outcome(panel[key]) if case else "" for arm, key in arms.items()})
    return outcomes


def control_rows(studies):
    for study in studies:
        norm_panels = {(case["id"], ctx["background_mask"]): indexed(ctx)
                       for case in study["published_month_norm_controls"]["cases"] for ctx in case["contexts"]}
        transfers = {(c["case_id"], c["background_mask"]): c
                     for c in study["published_month_angle_transfer"]["cases"]}
        for case in study["published_month_angle_sweep"]["cases"]:
            for ctx in case["contexts"]:
                panel = indexed(ctx)
                key = (case["id"], ctx["background_mask"])
                controls = norm_panels[key]
                for gain in PUBLISHED_COMPONENT_GAINS:
                    grid = Counter(outcome(panel[angle, gain]) for angle in PUBLISHED_MONTH_ANGLES)
                    half = (0, gain / 2)
                    yield {
                        "model": study["model"], "swap": case["id"], "component": case["mode"],
                        "endpoint": case["endpoint"], "background_mask": ctx["background_mask"], "gain": gain,
                        "omitted": outcome(panel["omitted", 0]), "fitted": outcome(panel[0, gain]),
                        "half_gain_fitted": outcome(panel[half]) if half in panel else "",
                        **{f"grid_{label}_of_12": grid[label] for label in OUTCOMES.values()},
                        "perpendicular_both_of_2": sum(both(controls[direction, gain]) for direction in
                                                       ("in_plane_positive", "in_plane_negative")),
                        "off_plane_both_of_4": sum(both(controls[f"off_plane_{seed}", gain]) for seed in range(4)),
                        **transfer_outcomes(transfers.get(key), gain),
                    }


def cardinal_fit(margins):
    """Return c, x and y for the least-squares first harmonic at four cardinal angles."""
    center = mean(margins[a] for a in (0, 90, 180, 270))
    return center, (margins[0] - margins[180]) / 2, (margins[90] - margins[270]) / 2


def angular_margin_rows(studies):
    """Use the four cardinal angles to predict a named two-token logit contrast."""
    for study in studies:
        for case in study["published_month_angle_sweep"]["cases"]:
            for ctx in case["contexts"]:
                panel = indexed(ctx)
                for gain in PUBLISHED_COMPONENT_GAINS:
                    for task in TASKS:
                        margins = {a: panel[a, gain][task]["month_minus_answer_logit"] for a in PUBLISHED_MONTH_ANGLES}
                        constant, x, y = cardinal_fit(margins)
                        for angle, observed in margins.items():
                            theta = radians(angle)
                            predicted = constant + x * cos(theta) + y * sin(theta)
                            yield {"model": study["model"], "swap": case["id"], "background_mask": ctx["background_mask"],
                                   "gain": gain, "question": task, "angle_deg": angle,
                                   "subset": "test" if angle % 90 else "fit", "month_minus_answer_logit": observed,
                                   "constant_prediction": constant, "harmonic_prediction": round(predicted, 9)}


def report(controls, margins):
    transitions = Counter((r["omitted"], r["fitted"]) for r in controls)
    print("Omitted → fitted across all discovery settings")
    for (before, after), count in sorted(transitions.items()):
        print(f"  {before} → {after}: {count}")
    losses = [r for r in controls if r["omitted"] == "both" and r["fitted"] == "number_only"]
    n = len(losses)
    half = [r for r in losses if r["half_gain_fitted"]]
    for label, field, trials in (("Grid", "grid_both_of_12", 12), ("Perpendicular", "perpendicular_both_of_2", 2),
                                  ("Off-plane", "off_plane_both_of_4", 4)):
        print(f"{label}, both answers: {sum(r[field] for r in losses)}/{n * trials} "
              f"across {sum(r[field] > 0 for r in losses)}/{n} fitted-loss settings")
    print(f"Half the fitted gain, both answers: {sum(r['half_gain_fitted'] == 'both' for r in half)}/{len(half)} "
          "with a measured half-gain arm")
    wordings = PUBLISHED_ANGLE_WORDINGS[1:]
    matched = [r for r in losses if all(r[f"{w}_omitted"] == "both" and r[f"{w}_fitted"] == "number_only"
                                        for w in wordings)]
    for label, rows in (("All original losses", losses), ("Failure repeated on both", matched)):
        for arm in ("omitted", "fitted", "chosen", "mirror"):
            each = [sum(r[f"{w}_{arm}"] == "both" for r in rows) for w in wordings]
            joint = sum(all(r[f"{w}_{arm}"] == "both" for w in wordings) for r in rows)
            print(f"{label}, {arm}: {each[0]}/{len(rows)}, {each[1]}/{len(rows)}, on both {joint}/{len(rows)}")
    for task in TASKS:
        test = [r for r in margins if r["question"] == task and r["subset"] == "test"]
        actual = "month_minus_answer_logit"
        sse = {field: sum((r[field] - r[actual]) ** 2 for r in test)
               for field in ("constant_prediction", "harmonic_prediction")}
        print(f"{task}, cross-angle squared error reduction: "
              f"{1 - sse['harmonic_prediction'] / sse['constant_prediction']:.4%} over {len(test)} held angles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated tables with their released copies.")
    args = parser.parse_args()
    _, studies = load(ROOT / "data")
    controls = list(control_rows(studies))
    margins = list(angular_margin_rows(studies))
    for name, rows in (("final-edit-controls.csv", controls), ("angle-margin-predictions.csv", margins)):
        path = ROOT / "results" / name
        data = render(rows)
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                parser.exit(1, f"Stale control table: {path.name}\n")
        else:
            path.write_bytes(data)
    report(controls, margins)


if __name__ == "__main__":
    main()
