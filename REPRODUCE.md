# Reproducibility

## Audit the archived measurements

Follow the installation commands in the [README](README.md), then run:

```sh
month-swap report
month-swap report --json > /tmp/month-swap-report.json
month-swap rebuild-published --cache-dir .cache/evidence --fetch --check data/published-counts.json
```

The last command obtains two checksum-pinned figure payloads from Anthropic and reproduces the published-counts file byte for byte. We use literal top-1 target ranks for Claude. The CPU replay uses a greedy first answer word and stores a literal first-token metric separately. See [the archival record](data/month-replay.json) for precise prompts, model revisions, patch positions, outputs, norms, ranks and score definitions.

## Run the model intervention on CPU

Python 3.12 and the recorded Torch 2.15.0, Transformers 5.24.1 and NumPy 2.5.5 versions define the replay environment. Checkpoint weights and calibration text are fetched separately. Use a local directory with space for both model weights and the environment. The runner loads float32 weights on CPU and uses four Torch threads. It checks recorded anchors. Exact logits may vary with platform and kernel.

```sh
python -m pip install '.[replay]'
month-swap fetch-models --scratch-dir .cache/models
mkdir -p build
cp data/month-replay.json build/month-replay.json
for model in qwen05 smol360; do
  replay-months --scratch-dir .cache/models --cache-dir .cache/evidence --fetch \
    --output build/month-replay.json --model "$model" --published-month-angle-transfer
done
```

The copy supplies the measured discovery angles for the transfer test and keeps the released data immutable. Results merge into the copy. Use <code>replay-months --help</code> for the base and extension flags. An empty output path without an extension runs the initial dose curves. For a new discovery angle sweep, make another copy and remove the prior <code>published_month_angle_transfer</code> field from each study in that copy before running <code>--published-month-angle-sweep</code>. This lets the new sweep write a different hash even when the old transfer measurements refer to the archived sweep. In a replay of the additional months, run SmolLM2 before Qwen to freeze the worked examples for both.

## Build the paper

Use Tectonic with a standard LaTeX bundle. The table fragments are generated directly from the checked measurements.

```sh
python scripts/paper_tables.py
tectonic --outdir build paper/month-swaps.tex
```

The tracked PDF is the reader copy. The generated table fragments are checked by <code>python scripts/paper_tables.py --check</code>. Model fits and model downloads are independent of building the paper.
