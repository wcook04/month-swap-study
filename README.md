# When Two Activation Edits Name the Same Month

[Read the paper (PDF)](https://github.com/wcook04/month-swap-study/releases/download/v0.1.6/month-swaps.pdf) · [Inspect the results](results/README.md) · [Reproduce on CPU](REPRODUCE.md) · [Earlier late-edit experiments](paper/late-edits.pdf)

Both Qwen2.5-0.5B and SmolLM2-360M answer **ten** for the number of *October* and **eight** for *Oct* in the study prompts. If we take the activation change from *Jul* to *Oct* and apply it while Qwen reads *July*, which answers will travel with it?

| Qwen July → October intervention | Name | Number | Holiday | Next month |
| --- | --- | --- | --- | --- |
| Copy the natural full-name October activation | October | ten | Halloween | November |
| Add the change measured between abbreviated cues | October | eight | Labor | September |

The expected number, holiday and successor each rank second under the imported edit in this case. Across both models, the imported edit names the target on all 48 prefixes. On 38 prefixes where the clean name and successor questions both work, it gets both right on 33. The other five successors each lose by less than 0.75 logits. [All four outputs on every prefix](results/transfer-failures.csv)

## What changes when the two edits give the name the same lead?

We scaled the within-format edit using only the naming question. It came within 0.03 logits of the imported edit’s winning margin on 36 of 48 prefixes. Of the 32 with clean successor answers, both edits gave the correct successor on 28. Only the within-format edit did on three, all targeting October. Both missed on one. The 48-row table shows the dose, both name margins, both successor tokens and the unmatched cases. [Inspect the cases behind Figure 3](results/matched-successors.csv) · [Full dose searches](data/prefix-matching.csv)

A second control gives the lens, PCA and random directions the same length on each prefix. At the shorter lens-derived length none named the target. At the larger PCA-derived length, PCA named it on 27/48 prefixes and the other two directions on zero. Gurnee et al. introduced the Jacobian lens and the original Claude month-swap task. [Equal-length results](results/prefix-matching.csv) · [Original study](https://transformer-circuits.pub/2026/workspace/)

## Verify the released measurements

```sh
git clone --branch v0.1.6 https://github.com/wcook04/month-swap-study.git
cd month-swap-study
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python scripts/transfer_failures.py --check
python scripts/prefix_matching.py --check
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

Cite Will Cook’s *When Two Activation Edits Name the Same Month* for the paired analyses and open-model controls. Credit Gurnee et al. for the Jacobian lens, prompts and Claude measurements. The companion notes identify the authors of each experiment and dataset. Original code is Apache-2.0. The Circuit-Diff table is CC BY 4.0. [Citation metadata](CITATION.cff) · [Source credits and terms](NOTICE) · [Code license](LICENSE)
