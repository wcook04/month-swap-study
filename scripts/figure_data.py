"""Prepare the five paper figures from verified study results."""

from itertools import groupby

from angle_controls import cardinal_fit, control_rows, earlier_state_groups
from gain_predictions import prediction_rows

from month_swap.report import both, indexed, number_only, worked_condition_name
from month_swap.replay import HELD_LAYER_ALTERNATE, HELD_LAYER_BASE


MODEL_NAMES = {"Qwen/Qwen2.5-0.5B": "Qwen", "HuggingFaceTB/SmolLM2-360M": "SmolLM2"}


def setting_label(model, swap, abbreviated=False):
    source, target = [m.title() for m in swap.split("-to-")]
    if abbreviated:
        source, target = source[:3], target[:3]
    return fr"{MODEL_NAMES[model]} {source} $\to$ {target}"


def strength_rows(studies):
    rows = []
    for study in studies:
        condition = study["conditions"][worked_condition_name(study)]
        for strength in study["strengths"]:
            points = [next(p for p in case["doses"] if p["alpha"] == strength)
                      for case in condition["cases"]]
            rows.append({"model": study["model"], "condition": worked_condition_name(study),
                         "strength": strength, "directions": len(points),
                         "number_hits": sum(p["number"]["target_hit"] for p in points),
                         "holiday_hits": sum(p["holiday"]["target_hit"] for p in points)})
    return rows


def repair_rows(studies, settings):
    selected = {(r["model"], r["case_id"], r["background_mask"], r["gain"]): r for r in settings}
    rows = []
    for study in studies:
        for case in study["published_month_angle_sweep"]["cases"]:
            for context in case["contexts"]:
                panel = indexed(context)
                if not both(panel["omitted", 0]):
                    continue
                for gain in (0.5, 1):
                    if not number_only(panel[0, gain]):
                        continue
                    choice = selected[study["model"], case["id"], context["background_mask"], gain]
                    for angle in range(0, 360, 30):
                        point = panel[angle, gain]
                        rows.append({"model": study["model"], "swap": case["id"],
                                     "background_mask": context["background_mask"], "gain": gain,
                                     "angle_deg": angle,
                                     "number": point["number"]["greedy_text"].strip(),
                                     "holiday": point["holiday"]["greedy_text"].strip(),
                                     "number_correct": point["number"]["target_hit"],
                                     "holiday_correct": point["holiday"]["target_hit"],
                                     "both_correct": both(point), "selection_gain": choice["selection_gain"],
                                     "angle_carried_to_rewordings": angle == choice["frozen_angle"]})
    return rows


def protocol_rows(studies):
    study = next(s for s in studies if s["model"] == "Qwen/Qwen2.5-0.5B")
    panel = study["published_month_angle_transfer"]
    case = next(c for c in panel["cases"] if c["case_id"] == "october-to-april" and c["background_mask"] == 4)
    rows = []
    for wording in case["wordings"]:
        name = wording["wording"]
        clean = panel["clean_baselines"][name]
        points = indexed(wording)
        gain = case["selection_gain"]
        for task in ("number", "holiday"):
            source = clean[case["source"]][task]
            row = {"model": study["model"], "swap": case["case_id"], "background_mask": case["background_mask"],
                   "gain": gain, "wording": name, "question": task, "query": source["prompt"].splitlines()[-1],
                   "final_token_id": source["final_token_id"], "target": clean[case["target"]][task]["expected_answer"],
                   "clean_source": source["greedy_text"].strip(), "first_edited_block": study["blocks"][0],
                   "last_edited_block": panel["late_blocks"][-1], "chosen_angle": case["frozen_angle"],
                   "mirror_angle": case["mirror_angle"]}
            for arm, key in (("omitted", ("omitted", 0)), ("fitted", (0, gain)),
                             ("chosen", (case["frozen_angle"], gain)), ("mirror", (case["mirror_angle"], gain))):
                readout = points[key][task]
                row[arm] = readout["greedy_text"].strip()
                row[arm + "_norm"] = readout["applied_norm"]
            rows.append(row)
    return rows


def four_answer_rows(report):
    witness = report["four_function_witness"]
    return [
        {"model": witness["model"], "case_id": witness["id"], "late_strength": strength,
         "question": question, "answer": result["answer"], "correct": result["hit"]}
        for strength, questions in witness["late_strengths"].items()
        for question, result in questions.items()
    ]


def figure_outputs(report, studies, angles):
    four_answers = four_answer_rows(report)
    strengths = strength_rows(studies)
    repairs = repair_rows(studies, report["open_models"]["wording_settings"])
    protocol = protocol_rows(studies)

    def mark(hit):
        return "hit" if hit else "miss"

    def macro(name, *args):
        return "\\" + name + "".join("{" + str(arg) + "}" for arg in args)

    def define(name, body):
        return "\\newcommand{\\" + name + "}{%\n" + "\n".join(body) + "%\n}"

    transfer = []
    for case in report["open_models"]["wording_settings"]:
        wordings = [case["wordings"][name] for name in ("starting_main", "counting_major")]
        label = setting_label(case["model"], case["case_id"])
        outcomes = [mark(row[field]) if row["repeated_failure"] else "na"
                    for field in ("frozen_repairs_failure", "mirror_repairs_failure") for row in wordings]
        transfer.append(macro("transferRow", len(transfer), label, f"{case['gain']:g}", *outcomes))

    # Sort correct answers above misses on each side. Keep unchanged answers
    # at the outside so the two questions that switch correctness cross once.
    by_arm = {strength: {r["question"]: r for r in four_answers if r["late_strength"] == strength}
              for strength in (2, 1.25)}
    tasks = ["number", "season", "holiday", "next_month"]
    positions = {strength: sorted(tasks, key=lambda task: not rows[task]["correct"])
                 for strength, rows in by_arm.items()}
    def answer_label(row):
        question = row["question"].replace("_", " ").capitalize()
        return question + r" $\cdot$ \emph{" + row["answer"] + "}"

    lines = []
    for task in tasks:
        left, right = (by_arm[strength][task] for strength in (2, 1.25))
        style = "black!45"
        if left["correct"] != right["correct"]:
            style = "targetink" if right["correct"] else "answerink,dashed"
        lines.append(macro("answerLine", answer_label(left), positions[2].index(task), mark(left["correct"]),
                           positions[1.25].index(task), mark(right["correct"]), style, answer_label(right)))
    curves = []
    for model, name in MODEL_NAMES.items():
        model_rows = [row for row in strengths if row["model"] == model]
        for task in ("number", "holiday"):
            coords = " ".join(f"({r['strength']:g},{r[task + '_hits']})" for r in model_rows)
            series = name.replace("2", "Two") + task.title()
            curves.append(define(series, [coords]))
            curves.append(define(series + "End", [str(model_rows[-1][task + "_hits"])]))

    raster = []
    for key, group in groupby(repairs, key=lambda row: (row["model"], row["swap"], row["background_mask"], row["gain"])):
        model, swap, mask, gain = key
        points = list(group)
        states = {(True, True): "both", (True, False): "number",
                  (False, True): "holiday", (False, False): "neither"}
        marks = ",".join(states[point["number_correct"], point["holiday_correct"]] for point in points)
        prior = {0: HELD_LAYER_BASE, 4: HELD_LAYER_ALTERNATE}[mask]
        prior_label = "/".join(f"{v:g}" for v in prior)
        chosen, = [p["angle_deg"] for p in points if p["angle_carried_to_rewordings"]]
        raster.append(macro("repairRow", len(raster), setting_label(model, swap, abbreviated=True), f"{gain:g}",
                            marks, sum(point["both_correct"] for point in points), chosen, prior_label))

    # These are possible allocations of the published marginal totals.
    # Align holiday losses with the first or last anonymous directions.
    published = report["published"]
    total = published["month_pairs"]
    start_number, end_number = published["hits"]["number"]
    start_holiday, end_holiday = published["hits"]["holiday"]
    gains, losses = end_number - start_number, start_holiday - end_holiday
    allocations = [macro("boundExample", i, overlap, gains, first, first + losses, total)
                   for i, (overlap, first) in enumerate(zip(
                       published["number_gain_and_holiday_loss"], (total - losses, 0), strict=True))]
    prompts = []
    transfer_example = []
    for row in protocol:
        if row["wording"] == "original":
            prefix, final = row["query"].rsplit(" ", 1)
            prompts.append(macro("promptExample", row["question"], prefix, final, row["target"],
                                 row["clean_source"], row["omitted"], row["fitted"], row["chosen"]))
        if row["question"] == "holiday":
            first, term, suffix = row["query"].split(" ", 2)
            query = first + r" \textbf{" + term + "} " + suffix
            stage = "Select" if row["wording"] == "original" else "Test"
            transfer_example.append(macro("wordingExample", stage, query, row["chosen"], row["mirror"]))
    original = {row["question"]: row for row in protocol if row["wording"] == "original"}
    geometry = [define("holidayEditNorm", [f"{original['holiday']['fitted_norm']:.2f}"]),
                define("numberEditNorm", [f"{original['number']['fitted_norm']:.2f}"])]
    for arm in ("mirror", "fitted", "chosen"):
        geometry.append(define(arm + "Holiday", [original["holiday"][arm]]))
    margins = {p["angle_deg"]: p["april_minus_easter_logit"] for p in angles}
    fit = cardinal_fit(margins)
    harmonic = [define(name, [f"{value:.9f}"]) for name, value in
                zip(("marginConstant", "marginCos", "marginSin"), fit, strict=True)]
    for subset, is_cardinal in (("marginFitPoints", True), ("marginHeldPoints", False)):
        coords = " ".join(f"({a},{margin:.6f})" for a, margin in margins.items()
                          if (a % 90 == 0) == is_cardinal)
        harmonic.append(define(subset, [coords]))
    half_gain = [r for r in prediction_rows(studies) if r["model"] == "Qwen/Qwen2.5-0.5B"
                 and r["swap"] == "october-to-april" and r["background_mask"] == 4 and r["question"] == "holiday"]
    gain_macros = [define("gainOmitted", [str(half_gain[0]["omission_logit_contrast"])]),
                   define("gainHeldPoints", [" ".join("({},{:.6f})".format(r["angle_deg"], r["observed_half_logit_contrast"])
                                                      for r in half_gain)])]
    state_cells = []
    for already_correct, states in earlier_state_groups(control_rows(studies)).items():
        y = "-.61" if already_correct else "-1.51"
        counts = [len(states) if already_correct else 0]
        counts.extend(sum(s[g]["fitted"] == "both" for s in states) for g in (.5, 1.0))
        state_cells.extend(macro("stateOutcome", x, y, n, len(states))
                           for x, n in zip(("6.64", "11.04", "15.36"), counts, strict=True))
    measurements = "\n".join((
        "% Generated by scripts/paper_tables.py from the verified measurement archive.",
        *geometry, *harmonic,
        define("protocolPrompts", prompts), define("transferExample", transfer_example),
        define("boundCases", allocations), *curves, define("repairGrid", raster), define("transferPoints", transfer),
        define("fourAnswerLines", lines), define("stateCells", state_cells), *gain_macros,
        define("leftHits", [str(sum(r["correct"] for r in by_arm[2].values()))]),
        define("rightHits", [str(sum(r["correct"] for r in by_arm[1.25].values()))]), "",
    ))
    return {"figure-2-strengths.csv": strengths, "figure-3-repair-angles.csv": repairs,
            "figure-5-four-answers.csv": four_answers, "protocol-october-april.csv": protocol}, measurements
