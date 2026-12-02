# Month Swap Study

Use the README as the public entry point. Preserve released measurements in
data/ as immutable files. Write CPU reruns under build/ and carry provenance
with any newly released pack. Regenerate the CSV views in results/ with
scripts/reader_tables.py and verify them with --check. Rebuild paper tables with scripts/paper_tables.py.

Before committing, run the report, the unittest suite, the repository layout
check and the paper table check. Keep model files, calibration text, caches
and private research records outside Git.
