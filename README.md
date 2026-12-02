# Which Month Information Transfers Across Questions?

[Read the paper (PDF)](https://github.com/wcook04/month-swap-study/releases/download/v0.1.5/month-swaps.pdf) · [Figure and table data](results/README.md#figure-data) · [Reproduce on CPU](REPRODUCE.md)

If an edit changes October to July inside a language model, will the same edit work when you ask for the month number, a holiday, or the following month? We fitted directions to month-name tokens using the Jacobian lens of Gurnee et al. and tested their coordinates on two open base models, Qwen2.5-0.5B and SmolLM2-360M. [Original Claude experiment](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) · [Our methods and earlier controls](docs/evidence.md)

## Inspect one swap

Edit the last token of *The month of October* in Qwen before revealing the question. The source and target are processed in the same template. Each row gives three continuations from one prefix cache.

| Change at block 9 | Number | Holiday | Next month |
| --- | --- | --- | --- |
| Unedited October | ten | Halloween | November |
| Copy the natural July activation | seven | Independence | August |
| Copy only the two fitted July coordinates | ten | Halloween | November |
| Keep the October coordinates and copy the rest | seven | Labor | August |

On the 56 question comparisons where both unedited prompts gave their own correct answer, the complete transplant gave 56 target answers, the projection 0, and the remainder 54. The projection still moved the score toward the target on 69 of all 72 readouts. Across models and pairs, the remainder retained 96.7–99.5% of the full displacement length. Stretching the projection to full length raised its score to 9/56. [Raw measurements](data/shared-prefix.csv) · [Paired score changes](results/prefix-margins.csv) · [Length controls](results/shared-prefix.csv)

## Names, abbreviations and a direct naming question

We repeated the intervention with four questions, including a request to name the month. We measured the change between October and July in full-name prompts and also applied it to prompts ending in *Oct*. The reverse transfer, alternate-format rank-two PCA basis, fitted lens directions and random-plane control are all included. [Raw measurements](data/prefix-transfer.csv) · [Per-model and paired-format outcomes](results/prefix-transfer.csv)

The cross-format change produced the target name on **48/48** edited prefixes. It also produced the target successor on **33/38** prefixes where both the name and successor questions had correct clean answers. On a Qwen July → October swap it answered **October**, **eight**, **Labor**, and **September**. All three designated attribute answers ranked second. The unscaled lens projection named the target in **0/48** cases. A rank-two plane fitted to the other format’s natural month activations did so in **27/48** and retained more of the donor displacement. [Joint outcomes and matched denominators](results/prefix-transfer.csv)

## Run the archive checks

```sh
git clone --branch v0.1.5 https://github.com/wcook04/month-swap-study.git
cd month-swap-study
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python scripts/prefix_margins.py --check
python scripts/prefix_transfer.py --check
```

These commands read the released measurements. The reproduction guide also runs both models from their pinned checkpoints and rebuilds the PDF. [Reproduction guide](REPRODUCE.md)

## Companion factual-swap analysis

- **Cross-model factual swaps.** Cheng et al. introduced the alignment method, and Parfenov released the small-model replication on CounterFact. Parfenov’s rotation yielded 66/206 donor answers, and our CPU replay yielded 59/206. Our control asks which of our successful swaps survive after removing the component along the two clean answer gradients. The remainder kept 24/59 donor answers. An equal-length random control kept 0/59. [Worked case and method](case-studies/fact-control.md) · [All 206 cases](results/fact-cases.csv)
- **Circuit-Diff dose reanalysis.** Friedman and Song released both answer scores for each feature intervention. We checked the two scores on the same row. At nonzero strength and KL ≤ 1 nat, 115 top-ranked doses reached the primary recovery target. In all 115, the other answer moved away from its own target. One random group recovered both. [Filter, exception and source rows](case-studies/circuit-diff.md)

The [research notes](docs/related-work.md) place these studies alongside the original month experiment and the follow-up controls.

## Repository map

| Directory | What to open there |
| --- | --- |
| [paper/](paper/) | The PDF, LaTeX manuscript, references, editable vector figures and generated tables. |
| [results/](results/README.md) | Rows behind paper figures and tables, plus the full month and factual-swap CSVs. |
| [data/](data/) | Archived measurements, upstream tables and their SHA-256 checksums. |
| [case-studies/](case-studies/) | The factual-swap control and Circuit-Diff reanalysis, each with its own command. |
| [docs/](docs/) | An evidence guide and notes on prior work. |
| [src/month_swap/](src/month_swap/) | The installed report and CPU replay commands. |
| [scripts/](scripts/) and [tests/](tests/) | CPU experiments, evidence-table generation and verification. |

## AI disclosure

OpenAI Codex assisted with implementing and running the experiments, analyzing the saved measurements, checking sources, and drafting and revising the paper and repository documentation.

## Citation and data credit

Cite Will Cook’s *Which Month Information Transfers Across Questions?* for the paired analyses and open-model controls. Credit Gurnee et al. for the Jacobian lens, prompts and Claude measurements. The companion notes identify the authors of each experiment and dataset. Original code is Apache-2.0. The Circuit-Diff table is CC BY 4.0. [Citation metadata](CITATION.cff) · [Source credits and terms](NOTICE) · [Code license](LICENSE)
