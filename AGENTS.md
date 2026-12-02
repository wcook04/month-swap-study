# Month Swap Study

Use the README as the public entry point. Preserve released measurements in
`data/` as immutable files. Write CPU reruns under `build/` and carry provenance
with any newly released pack. Keep model files, calibration text, caches and
private research records outside Git.

Use `scripts/reader_tables.py` for the full case CSVs and
`scripts/paper_tables.py` for the paper tables, LaTeX fragments and figure
measurements. Use `scripts/angle_controls.py`, `scripts/competitor_controls.py`
and `scripts/gain_predictions.py` for the corresponding control and prediction
CSVs. These five scripts accept `--check`. Run `python scripts/shared_prefix.py`
to summarize the released prefix results or add `--check` to verify the saved
summary. Use `scripts/prefix_margins.py --check` to verify the paired clean-target
margin analysis and `scripts/prefix_transfer.py --check` for the four-question
name and abbreviation study. See [REPRODUCE.md](REPRODUCE.md) for the CPU commands.

Use `scripts/transfer_failures.py --check` for the per-prefix outcomes and
`scripts/prefix_matching.py --check` for matched-length and matched-name comparisons.
Run `scripts/context_audit.py --check`, `scripts/alternative_doses.py --check` and
`scripts/context_codes.py --check` for the context comparisons.
Run `scripts/row_order.py --check` and `scripts/cue_cache.py --check` for the revised weekday paper.
`scripts/weekday_figures.py` supplies the reader tables and figure inputs through `scripts/paper_tables.py`.
Build both `paper/month-swaps.tex` and `paper/late-edits.tex` when the source changes.

Before committing, run the report, the unittest suite, the repository layout
check and the paper table and control checks.
