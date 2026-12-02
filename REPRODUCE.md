# Reproducibility

## Start from the published paper

The links in the paper use release `v0.1.3`. To reproduce that version, clone the tag and run the commands below from its root. Use Python 3.12 for the full CPU replay.

```sh
git clone --branch v0.1.3 https://github.com/wcook04/month-swap-study.git
cd month-swap-study
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Audit the archived measurements

Read the [figure data, paper tables and column definitions](results/README.md#paper-tables), then run these commands to recompute them.

```sh
month-swap report
python scripts/paper_tables.py --check
python scripts/angle_controls.py --check
month-swap report --json > /tmp/month-swap-report.json
month-swap rebuild-published --cache-dir .cache/evidence --fetch --check data/published-counts.json
```

The last command obtains two checksum-pinned figure payloads from Anthropic and reproduces the published-counts file byte for byte. We use literal top-1 target ranks for Claude. The CPU replay uses a greedy first answer word and stores a literal first-token metric separately. See [the archival record](data/month-replay.json) for precise prompts, model revisions, patch positions, outputs, norms, ranks and score definitions.

The control script verifies both new CSVs and prints the joint outcomes for omission, the fitted edit, half gain, rotations within the plane and four controls outside it. It then estimates the curve from four angles per prompt and scores the remaining eight. All inputs are included in the clone.

The JSON report includes all seven original loss settings with answers for all four controls at each wording. It also regenerates the 48-sweep coverage summary and joins the five settings that repeat the failure under both paraphrases.

For the separate [factual-swap control](case-studies/fact-control.md), run
<code>month-swap fact-control</code>. This checks every saved vector decomposition,
first-order prediction and case total without loading a checkpoint.

For the [Circuit-Diff comparison](case-studies/circuit-diff.md), run `month-swap circuit-diff`. It verifies the unmodified source table against its upstream SHA-256 digest and recomputes the per-arm results. Both companion commands use saved measurements.

The [reader tables](results/README.md) can be regenerated with `python scripts/reader_tables.py`. Use `--check` for a byte comparison. Run `python -m unittest discover -s tests` and `python scripts/check_layout.py` to check the release.

## Run the model intervention on CPU

Python 3.12 and the recorded Torch 2.15.0, Transformers 5.24.1 and NumPy 2.5.5 versions define the replay environment. Checkpoint weights and calibration text are fetched separately. Use a local directory with space for both model weights and the environment. The runner loads float32 weights on CPU and uses four Torch threads. It checks recorded anchors. Exact logits may vary with platform and kernel.

```sh
python -m pip install '.[replay]'
month-swap fetch-models --scratch-dir .cache/models
month-swap reproduce --scratch-dir .cache/models --cache-dir .cache/evidence --fetch \
  --output build/wording-replay.json
```

This verifies the answers, ranks, logit margins and applied norms for the archived wording-transfer
conditions. It writes a new output only after both models pass. Use <code>--model qwen05</code> or
<code>--model smol360</code> to run one model. Use <code>--refit-angles</code> to rerun the
discovery sweep first, then select the frozen angles again and test the two paraphrases. To run that full comparison:

```sh
month-swap reproduce --scratch-dir .cache/models --cache-dir .cache/evidence --fetch \
  --refit-angles --output build/discovery-and-wording.json
```

Expect 300 discovery and 63 wording pairs per model, including their omission controls. The output path must be new.

For other controls, <code>replay-months --help</code> lists the base run and extensions.
Write experiments to a disposable copy of <code>data/month-replay.json</code>. An empty
output path without an extension runs the initial dose curves. For a replay of the
additional months, run SmolLM2 first to freeze the worked examples, then run Qwen.

## Build the paper

Use Tectonic with a standard LaTeX bundle. The table fragments and figure measurements are generated from the checked archive. Tectonic draws the five figures, the model intervention diagram and the overlap diagram in Table 1 with TikZ during the same build.

```sh
python scripts/angle_controls.py
python scripts/paper_tables.py
mkdir -p build
tectonic --outdir build paper/month-swaps.tex
```

The tracked PDF is the reader copy. The generated table fragments, figure inputs and linked CSVs are checked by <code>python scripts/paper_tables.py --check</code>. Model fits and model downloads are independent of building the paper.
