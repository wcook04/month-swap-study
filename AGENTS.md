# Month Swap Study

Use the README as the public entry point. Preserve released measurements in
data/ as immutable files. Write CPU reruns under build/ and carry provenance
with any newly released pack. Use scripts/reader_tables.py for the full case CSVs. Use scripts/paper_tables.py
for the paper-specific CSVs, LaTeX table fragments and figure measurements. Use scripts/angle_controls.py for matched controls and held-angle predictions. All three accept --check.

Before committing, run the report, the unittest suite, the repository layout
check and the paper table check. Keep model files, calibration text, caches
and private research records outside Git.
