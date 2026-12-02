"""Check research repository roles using Git's candidate tree."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "README.md", "REPRODUCE.md", "docs/evidence.md", "docs/related-work.md", "AGENTS.md", "NOTICE", "LICENSE", "CITATION.cff",
    "pyproject.toml", ".gitignore", ".gitleaks.toml", ".github/workflows/check.yml", "data/checksums.json",
    "data/published-counts.json", "data/month-replay.json", "data/fact-control.json",
    "data/parfenov-qwen05-to-smol360.json", "data/circuit-diff-doses.csv", "case-studies/circuit-diff.md", "src/month_swap/circuit_diff.py",
    "results/table-1-month-counts.csv", "results/table-2-october-april.csv", "results/table-3-wording-transfer.csv",
    "results/README.md", "results/month-angles.csv", "results/fact-cases.csv", "scripts/reader_tables.py",
    "data/fact-control.f32.gz", "case-studies/fact-control.md", "paper/month-swaps.tex", "paper/month-swaps.pdf",
    "paper/references.tex", "paper/tables/published-rows.tex", "paper/tables/angle-rows.tex", "paper/tables/transfer-rows.tex",
    "paper/figures/diagrams.tex", "paper/figures/measurements.tex", "results/figure-2-strengths.csv",
    "results/figure-3-repair-angles.csv", "results/figure-5-four-answers.csv", "scripts/figure_data.py", "results/protocol-october-april.csv",
    "scripts/competitor_controls.py", "results/competitor-controls.csv", "tests/test_competitor_controls.py",
    "scripts/gain_predictions.py", "results/gain-predictions.csv", "tests/test_gain_predictions.py",
    "scripts/row_order.py", "tests/test_row_order.py", "data/row-order.csv", "results/row-order.csv",
    "scripts/cue_cache.py", "tests/test_cue_cache.py", "data/cue-cache.csv", "results/cue-cache.csv",
    "scripts/weekday_figures.py", "results/weekday-source-errors.csv", "results/weekday-row-predictions.csv",
    "results/month-conflict-groups.csv", "results/weekday-cache-readouts.csv",
    "scripts/context_audit.py", "tests/test_context_audit.py", "results/context-audit.csv", "results/context-conflicts.csv",
    "scripts/context_codes.py", "tests/test_context_codes.py", "data/context-codes.csv", "results/context-codes.csv",
    "scripts/alternative_doses.py", "tests/test_alternative_doses.py", "data/alternative-doses.csv", "results/alternative-doses.csv",
    "paper/late-edits.tex", "paper/late-edits.pdf", "scripts/transfer_failures.py", "tests/test_transfer_failures.py",
    "results/matched-successors.csv", "results/transfer-failures.csv", "scripts/prefix_matching.py", "tests/test_prefix_matching.py",
    "paper/tables/matched-lengths.tex", "data/prefix-matching.csv", "results/prefix-matching.csv",
    "paper/tables/cue-rows.tex", "data/prefix-transfer.csv", "results/prefix-transfer.csv", "scripts/prefix_transfer.py", "tests/test_prefix_transfer.py",
    "results/prefix-margins.csv", "scripts/prefix_margins.py", "tests/test_prefix_margins.py",
    "data/shared-prefix.csv", "results/shared-prefix.csv", "scripts/shared_prefix.py", "tests/test_shared_prefix.py",
    "paper/tables/prefix-rows.tex", "scripts/angle_controls.py", "results/final-edit-controls.csv", "results/angle-margin-predictions.csv",
    "tests/test_angle_controls.py", "scripts/check_layout.py", "scripts/paper_tables.py", "tests/test_report.py",
    "src/month_swap/__init__.py", "src/month_swap/report.py", "src/month_swap/reproduce.py", "src/month_swap/replay.py",
    "src/month_swap/published.py", "src/month_swap/sources.py", "src/month_swap/fact_control.py",
}


def candidate_paths(index):
    args = ["git", "ls-files", "-z", "--cached"]
    if not index:
        args.extend(["--others", "--exclude-standard"])
    paths = {name.decode() for name in subprocess.check_output(args, cwd=ROOT).split(b"\0") if name}
    return paths if index else {name for name in paths if (ROOT / name).is_file()}


def violations(paths):
    missing = REQUIRED - paths
    misplaced = []
    for name in paths - REQUIRED:
        path = PurePosixPath(name)
        if path.parent not in (PurePosixPath("tests"), PurePosixPath("src/month_swap")) or path.suffix != ".py":
            misplaced.append(name)
    return sorted(missing), sorted(misplaced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true")
    args = parser.parse_args()
    missing, misplaced = violations(candidate_paths(args.index))
    if missing or misplaced:
        parser.exit(1, f"Missing release routes: {missing}\nUnexpected file placements: {misplaced}\n")
    print("Repository layout verified.")


if __name__ == "__main__":
    main()
