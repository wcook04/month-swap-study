# Whose Answer Does a Month Swap Transfer?

[Read the paper (PDF)](https://github.com/wcook04/month-swap-study/releases/download/v0.1.7/month-swaps.pdf) · [Inspect the results](results/README.md) · [Reproduce on CPU](REPRODUCE.md) · [Earlier late-edit experiments](paper/late-edits.pdf)

Both models in this study answer **ten** for the number of *October* and **eight** for *Oct*. When a change measured between abbreviated month cues is applied to a full-name cue, both models can give the donor’s **eight** in the recipient’s sentence.

| Question | Donor answer | Recipient answer | A third answer |
| --- | ---: | ---: | ---: |
| Number | 11 | 0 | 1 |
| Holiday | 9 | 12 | 3 |
| Next month | 2 | 10 | 0 |

The table includes every readout where the unedited donor and recipient targets gave different answers. Across the 48 disagreements each context accounted for 22 edited answers. The model named the intended month on all 48 prefixes. [Inspect the 48 cases](results/context-conflicts.csv) · [Check the denominators](results/context-audit.csv)

We also tested whether another activation edit that names the month equally strongly gives the same successor, including the effect of choosing a different dose that matches the name. A separate weekday experiment changes which color a day denotes and lets a new assignment arrive after the edit. [Alternative naming matches](results/alternative-doses.csv) · [Weekday chart results](results/context-codes.csv)

On Qwen, a Monday → Tuesday edit answered **Tuesday** when asked the day, **blue** from the original chart, **white** under one later chart, and **purple** under another. Across both models the imported and within-context edits succeeded on the same 35/40 eligible later-chart questions. Twelve prefixes passed the clean checks for both later charts, all in Qwen. [Weekday measurements](data/context-codes.csv)

Gurnee et al. introduced the Jacobian lens and the original Claude flexible-generalization task. This repository supplies the open-model cue interventions, paired controls and weekday follow-up. [Original study](https://transformer-circuits.pub/2026/workspace/) · [Related work](docs/related-work.md)

## Verify the released measurements

```sh
git clone --branch v0.1.7 https://github.com/wcook04/month-swap-study.git
cd month-swap-study
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python scripts/context_audit.py --check
python scripts/alternative_doses.py --check
python scripts/context_codes.py --check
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

Cite Will Cook’s *Whose Answer Does a Month Swap Transfer?* for the paired analyses and open-model controls. Credit Gurnee et al. for the Jacobian lens, prompts and Claude measurements. The companion notes identify the authors of each experiment and dataset. Original code is Apache-2.0. The Circuit-Diff table is CC BY 4.0. [Citation metadata](CITATION.cff) · [Source credits and terms](NOTICE) · [Code license](LICENSE)
