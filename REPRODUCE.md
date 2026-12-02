# Reproducibility

## Start from the published paper

Clone release `v0.1.8` and run the commands from its root. Use Python 3.12 for the full CPU replay.

```sh
git clone --branch v0.1.8 https://github.com/wcook04/month-swap-study.git
cd month-swap-study
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Audit the archived measurements

These commands verify the generated tables and summarize the shared-prefix results using the files included in the clone. [Figure and table data](results/README.md#figure-data)

```sh
month-swap report
python scripts/paper_tables.py --check
python scripts/angle_controls.py --check
python scripts/competitor_controls.py --check
python scripts/gain_predictions.py --check
python scripts/shared_prefix.py
python scripts/shared_prefix.py --check
python scripts/prefix_margins.py --check
python scripts/prefix_transfer.py --check
python scripts/transfer_failures.py --check
python scripts/prefix_matching.py --check
python scripts/context_audit.py --check
python scripts/alternative_doses.py --check
python scripts/context_codes.py --check
python scripts/row_order.py --check
python scripts/cue_cache.py --check
```

The competitor check reconstructs the effect of dropping one token from the archived ranking. It reports six of seven fitted holiday losses with no higher-ranked token after exclusion, then breaks down the successor results by schedule and dose. The gain check predicts the half-gain margin from the omitted state and four full-gain measurements. It reports 576 held-out margins and a pooled error of about 0.43 logits. The shared-prefix report reads the [864 raw records](data/shared-prefix.csv) and counts target-token wins where both the clean source and clean target prompts pass. The check verifies the [saved summary](results/shared-prefix.csv).

Use the case command to inspect the archived controls for one swap. The report also accepts a JSON flag.

```sh
month-swap case october-to-april --model qwen05
month-swap report --json
```

The report includes all seven original fitted holiday-loss settings and their rewordings. The [archive](data/month-replay.json) records exact prompts, model revisions, patch positions, outputs, norms and ranks. The Claude analysis uses literal top-1 token ranks. The late-edit replay also stores a greedy first-answer score with limited alias handling. The shared-prefix CSV records literal answer and winning token IDs.

The published-data check covers both original Claude figures.

```sh
month-swap rebuild-published --cache-dir .cache/evidence --fetch --check data/published-counts.json
```

This command fetches two checksum-pinned figure payloads from Anthropic and compares the rebuilt published counts byte for byte. [Extraction and eligibility rules](docs/evidence.md)

For the separate [factual-swap control](case-studies/fact-control.md), run `month-swap fact-control` to check every saved vector decomposition, first-order prediction and case total. For the [Circuit-Diff comparison](case-studies/circuit-diff.md), run `month-swap circuit-diff` to verify the source table against its upstream SHA-256 digest and recompute the per-arm results. Both commands use saved measurements.

Use `python scripts/reader_tables.py --check` for the full case CSVs. Run `python -m unittest discover -s tests` and `python scripts/check_layout.py` to check the release.

## Run the model interventions on CPU

The replay uses Python 3.12, Torch 2.15.0, Transformers 5.24.1 and NumPy 2.5.5. The checkpoint and calibration files are fetched separately. Use a local directory with space for both checkpoints and the Python environment. The runner loads float32 weights on CPU with four Torch threads. Exact logits can vary by platform and kernel.

```sh
python -m pip install '.[replay]'
month-swap fetch-models --scratch-dir .cache/models
```

### Reorder the weekday charts and replace the cue cache

Use the installed replay environment and downloaded checkpoints from the two commands above. Run the experiments sequentially. The row-order runner checks its new forward passes against clean controls and includes the fixed-order rows from the previous archive. The cache runner manipulates only the final cue position, through the specified block or after it, and checks all four original conditions against the released measurements.

```sh
python scripts/row_order.py --run --scratch-dir .cache/models --output build/row-order.csv
python scripts/row_order.py --compare build/row-order.csv
python scripts/cue_cache.py --run --scratch-dir .cache/models --output build/cue-cache.csv
python scripts/cue_cache.py --compare build/cue-cache.csv
```

The [evidence index](results/README.md) links the compact reader tables and full per-trial records. `python scripts/paper_tables.py --check` verifies the evidence tables and figure inputs.

### Re-evaluate all sampled naming matches and run the weekday experiment

After the install and model fetch above, run the two experiments sequentially. The first reads the frozen month naming grids and scores each matching gain on all four questions. The second constructs the two pre-edit and two post-edit weekday charts from its released source. Both runners check the pinned checkpoint files.

```sh
python scripts/alternative_doses.py --run --scratch-dir .cache/models --output build/alternative-doses.csv
python scripts/alternative_doses.py --compare build/alternative-doses.csv
python scripts/context_codes.py --run --scratch-dir .cache/models --output build/context-codes.csv
python scripts/context_codes.py --compare build/context-codes.csv
```

To audit the original month errors without loading weights, run `python scripts/context_audit.py --check`. The [conflict table](results/context-conflicts.csv) lists each informative question with both natural predictions and the edited output.

### Match the edit lengths and the naming margins

```sh
python scripts/prefix_matching.py --run --fetch --scratch-dir .cache/models --cache-dir .cache/evidence --output build/matching.csv
python scripts/prefix_matching.py --compare build/matching.csv
```

Run this command from a fresh clone after installing the replay dependencies and fetching the two pinned checkpoints as above. For each prefix it uses the lens and PCA projection lengths measured on that specific prefix. The second comparison uses only the name continuation to choose a within-format donor dose. The release contains 1,536 requested readouts, with explicit missing outcomes for unmatched doses. Use the [48-row figure data](results/matched-successors.csv) to find a prefix and the raw file to inspect every probe. On the release CPU stack, `cmp build/matching.csv data/prefix-matching.csv` checks for a byte-for-byte match. [CPU runner](scripts/prefix_matching.py) · [Raw measurements](data/prefix-matching.csv) · [Results](results/prefix-matching.csv)

### Compare full month names and abbreviations

```sh
python scripts/prefix_transfer.py --run --fetch --scratch-dir .cache/models --cache-dir .cache/evidence --output build/transfer.csv
python scripts/prefix_transfer.py --compare build/transfer.csv
```

The runner fits the full-name lens directions, runs all 12 ordered pairs in both formats on each model, and branches each edited prefix into four questions. It records the actual post-cast coordinate error for the in-plane and complementary patches, clean winner IDs, token ranks, direction lengths and margins. Within-format and cross-format transplants use the same recipient. The PCA basis uses the four natural month states from the other format. Compare the saved raw CSV byte for byte with `cmp build/transfer.csv data/prefix-transfer.csv` on the matching CPU stack. [Measurements](data/prefix-transfer.csv) · [Summary](results/prefix-transfer.csv)

### Reproduce the original three-question prefix

```sh
python scripts/shared_prefix.py --run --scratch-dir .cache/models --cache-dir .cache/evidence --fetch \
  --output build/prefix.csv
```

Use a new output path. The script fits the month-token lens directions, builds one cache per edited prefix and gives a copy to each question. It checks that the tokenization splits at the branch point and that clean cached logits agree with a direct forward pass. It writes the raw CSV and prints the counts for each model, intervention and question.

```sh
python scripts/shared_prefix.py --compare build/prefix.csv
```

The comparison requires exact agreement for token outcomes, IDs and ranks. It compares norms and logit margins with absolute tolerance 0.0002 and relative tolerance 0.00002. For an exact byte comparison in the same environment, use `cmp data/shared-prefix.csv build/prefix.csv`. [Released raw measurements](data/shared-prefix.csv)

### Replay the earlier angle and wording runs

```sh
month-swap reproduce --scratch-dir .cache/models --cache-dir .cache/evidence --fetch \
  --output build/wording-replay.json
```

This verifies the answers, ranks, logit margins and edit lengths of the archived wording-transfer conditions. Use `--model qwen05` or `--model smol360` for one checkpoint. Use `--refit-angles` to repeat the discovery sweep first and select the angles again.

```sh
month-swap reproduce --scratch-dir .cache/models --cache-dir .cache/evidence --fetch \
  --refit-angles --output build/discovery-and-wording.json
```

Expect 300 discovery and 63 wording pairs per model, including omission controls. The output path must be new.

For other controls, `replay-months --help` lists the base run and extensions. Write experiments to a disposable copy of `data/month-replay.json`. A new output path without an extension runs the initial dose curves. For the additional-month replay, run SmolLM2 first to select the order of the worked examples and then run Qwen with that order frozen.

## Build the paper

Use Tectonic with a standard LaTeX bundle. The build draws the TikZ figures from the LaTeX sources and reads the generated table fragments.

```sh
python scripts/angle_controls.py
python scripts/competitor_controls.py
python scripts/gain_predictions.py
python scripts/paper_tables.py
mkdir -p build
tectonic --outdir build paper/month-swaps.tex
tectonic --outdir build paper/late-edits.tex
```

The tracked PDF is the reader copy. The paper build uses the released CSVs and measurement archive. Model fitting and downloads are separate.
