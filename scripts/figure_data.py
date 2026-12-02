"""Prepare the five paper figures from verified study results."""

from itertools import groupby

from month_swap.report import both, indexed, number_only, worked_condition_name


MODEL_NAMES = {"Qwen/Qwen2.5-0.5B": "Qwen", "HuggingFaceTB/SmolLM2-360M": "SmolLM2"}


def setting_label(model, swap):
    source, target = swap.split("-to-")
    return fr"{MODEL_NAMES[model]} {source.title()} $\to$ {target.title()}"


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


def repair_rows(studies):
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
                    for angle in range(0, 360, 30):
                        point = panel[angle, gain]
                        rows.append({"model": study["model"], "swap": case["id"],
                                     "background_mask": context["background_mask"], "gain": gain,
                                     "angle_deg": angle,
                                     "number": point["number"]["greedy_text"].strip(),
                                     "holiday": point["holiday"]["greedy_text"].strip(),
                                     "number_correct": point["number"]["target_hit"],
                                     "holiday_correct": point["holiday"]["target_hit"],
                                     "both_correct": both(point)})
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
    repairs = repair_rows(studies)

    def mark(hit):
        return "hit" if hit else "miss"

    def macro(name, *args):
        return "\\" + name + "".join("{" + str(arg) + "}" for arg in args)

    def define(name, body):
        return "\\newcommand{\\" + name + "}{%\n" + "\n".join(body) + "%\n}"

    number, = {row["number"] for row in angles}
    sweep = [macro("sweepPoint", row["angle_deg"], row["holiday"],
                   mark(row["number_target_rank"] == 1), mark(row["holiday_target_rank"] == 1))
             for row in angles]
    transfer = []
    for case in report["open_models"]["wording_settings"]:
        wordings = [case["wordings"][name] for name in ("starting_main", "counting_major")]
        if all(row["repeated_failure"] for row in wordings):
            label = setting_label(case["model"], case["case_id"])
            outcomes = [mark(row[field]) for field in ("frozen_repairs_failure", "mirror_repairs_failure")
                        for row in wordings]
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
            curves.append(define(name.replace("2", "Two") + task.title(), [coords]))

    raster = []
    for key, group in groupby(repairs, key=lambda row: (row["model"], row["swap"], row["background_mask"], row["gain"])):
        model, swap, _, gain = key
        points = list(group)
        marks = ",".join(mark(point["both_correct"]) for point in points)
        raster.append(macro("repairRow", len(raster), setting_label(model, swap), f"{gain:g}",
                            marks, sum(point["both_correct"] for point in points)))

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
    number_hits = sum(row["number_target_rank"] == 1 for row in angles)
    measurements = "\n".join((
        "% Generated by scripts/paper_tables.py from the verified measurement archive.",
        define("sweepNumber", [number]), define("sweepNumberHits", [str(number_hits)]), define("sweepPoints", sweep),
        define("boundCases", allocations), *curves, define("repairGrid", raster), define("transferPoints", transfer),
        define("fourAnswerLines", lines), "",
    ))
    return {"figure-2-strengths.csv": strengths, "figure-3-repair-angles.csv": repairs,
            "figure-5-four-answers.csv": four_answers}, measurements
