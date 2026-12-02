# Naming Monday, Looking Up Thursday

[Read the paper (PDF)](https://github.com/wcook04/month-swap-study/releases/download/v0.1.9/month-swaps.pdf) · [Inspect the results](results/README.md) · [Reproduce on CPU](REPRODUCE.md) · [Month-swap supplement](paper/late-edits.pdf)

Qwen can name the day **Monday** and still give **Thursday’s color** from a chart it sees afterward. In one edited prompt, the chart assigns black to Monday and pink to Thursday. The model gives pink, with black in second place. Across the two checkpoints, every one of the five eligible fixed-order lookup failures returned the source day’s color. [See all five cases](results/weekday-source-errors.csv)

We test two explanations using the same weekday and color assignments.

- **Does the edit preserve a row number?** We change the order of the late chart while holding the edited prefix, question and weekday–color mapping fixed. The reader table shows the cases where the target weekday, original source and two earlier row positions each predict a different color. [Four competing predictions per lookup](results/weekday-row-predictions.csv) · [Coverage by model and order](results/row-order.csv)
- **Can the model still read the original cue?** We replace the cue’s early attention keys and values while holding the later entries of its edited cache fixed. The source and natural target caches supply the two controls. [Every paired lookup](results/cue-cache.csv)

For 17 of 52 edited prefix–chart pairs with at least two clean-eligible orders, moving the rows changed whether the lookup was correct. Only eight clean lookups distinguished all four rules. Six gave the same first-listed color, pink, so those cases cannot tell us which row rule the model used. On the original charts, replacing the early cue entries corrected all five source-color misses and preserved the other 35 correct answers.

The project began with the month experiment of Gurnee and colleagues at Anthropic. The paper compares the weekday edit with earlier interventions on entity representations, attention keys and values, and stored prompt caches. [Primary sources and the comparisons they support](docs/related-work.md#primary-sources-for-the-weekday-experiment)

Across all 96 fixed-order lookups, replacing the early cue entries reproduced the unedited target’s answer every time. That includes 36 natural answers that missed the assigned color. [Inspect all four continuations of each prefix](results/weekday-cache-readouts.csv)

Our month experiments contribute the open-model comparisons between actual donor and recipient answers, naming-matched controls and equal-length projections. Eight distinct natural disagreements give 48 repeated readouts. [Eight cases](results/month-conflict-groups.csv) · [Month supplement](paper/late-edits.pdf) · [Original study](https://transformer-circuits.pub/2026/workspace/)

## Verify the released measurements

```sh
git clone --branch v0.1.9 https://github.com/wcook04/month-swap-study.git
cd month-swap-study
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python scripts/row_order.py --check
python scripts/cue_cache.py --check
```

The [reproduction guide](REPRODUCE.md) also runs the models and rebuilds the paper and its supplement. The [evidence guide](docs/evidence.md) traces the earlier three-question, four-question and late-edit studies to their original files.

## Companion factual-swap analysis

- **Cross-model factual swaps.** Cheng et al. introduced the alignment method, and Parfenov released the small-model replication on CounterFact. Parfenov’s rotation yielded 66/206 donor answers, and our CPU replay yielded 59/206. Our control asks which of our successful swaps survive after removing the component along the two clean answer gradients. The remainder kept 24/59 donor answers. An equal-length random control kept 0/59. [Worked case and method](case-studies/fact-control.md) · [All 206 cases](results/fact-cases.csv)
- **Circuit-Diff dose reanalysis.** Friedman and Song released both answer scores for each feature intervention. We checked the two scores on the same row. At nonzero strength and KL ≤ 1 nat, 115 top-ranked doses reached the primary recovery target. In all 115, the other answer moved away from its own target. One random group recovered both. [Filter, exception and source rows](case-studies/circuit-diff.md)

The [research notes](docs/related-work.md) place these studies alongside the original month experiment and the follow-up controls.

## Repository map

| Directory | What to open there |
| --- | --- |
| [paper/](paper/) | Paper and supplement PDFs, LaTeX sources, editable figures and generated tables. |
| [results/](results/README.md) | Rows behind paper figures and tables, plus the full month and factual-swap CSVs. |
| [data/](data/) | Archived measurements, upstream tables and their SHA-256 checksums. |
| [case-studies/](case-studies/) | The factual-swap control and Circuit-Diff reanalysis, each with its own command. |
| [docs/](docs/) | An evidence guide and notes on prior work. |
| [src/month_swap/](src/month_swap/) | The installed report and CPU replay commands. |
| [scripts/](scripts/) and [tests/](tests/) | CPU experiments, evidence-table generation and verification. |

## AI disclosure

OpenAI Codex assisted with implementing and running the experiments, analyzing the saved measurements, checking sources, and drafting and revising the paper and repository documentation.

## Citation and data credit

Cite Will Cook’s *Naming Monday, Looking Up Thursday* for the weekday and month experiments. Credit Gurnee et al. for the Jacobian lens, prompts and Claude measurements. The companion notes identify the authors of each experiment and dataset. Original code is Apache-2.0. The Circuit-Diff table is CC BY 4.0. [Citation metadata](CITATION.cff) · [Source credits and terms](NOTICE) · [Code license](LICENSE)
