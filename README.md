# Naming Monday, Looking Up Thursday

[Read the paper (PDF)](https://github.com/wcook04/month-swap-study/releases/download/v0.1.15/month-swaps.pdf) · [Inspect the results](results/README.md) · [Reproduce on CPU](REPRODUCE.md) · [Month-swap supplement](paper/late-edits.pdf)

What changes when a language model is made to report a different weekday? We give two models a text prompt ending in *Chosen weekday: Thursday* or another weekday, then edit the activation at that token. We compare the edited prompt with a prompt that actually names the intended day. In one Qwen example, both runs complete *The chosen weekday is* with **Monday**. On a separate continuation we supply a chart assigning black to Monday and pink to Thursday. The prompt that says Monday gives **black**. The edited prompt still gives **pink**. [Example and per-query predictions](data/context-codes.csv)

The residual edit takes effect after earlier layers have stored attention keys and values for the original weekday. We replace those entries with the corresponding entries from the unedited target prompt, keeping the later entries fixed. All 48 weekday predictions stay correct. Of 96 new-chart lookups, there are 40 on which both unedited prompts correctly retrieve their own day’s color. Before replacement, five of these 40 give the original weekday’s color. Replacement corrects all five and raises the target color’s margin over its strongest rival on all 40. [Five errors](results/weekday-source-errors.csv) · [Paired measurements](results/weekday-cache-readouts.csv) · [Cache construction](scripts/cue_cache.py)

| On the fixed charts | Original edit | After replacing the early entries |
| --- | ---: | ---: |
| Correct color, both unedited weekdays correct | 35/40 | 40/40 |
| Correct color, all lookups | 53/96 | 60/96 |
| Same winning token as the unedited target, all lookups | 87/96 | 96/96 |

The last row includes all 36 cases in which the natural target gave a wrong answer. Nine winning tokens changed across all 96 lookups. Seven became correct and two switched to another wrong answer that matched the unedited target. [All cache conditions](results/cue-cache.csv)

A separate experiment changed the row order while keeping the edited prefix and weekday–color assignments fixed. For 17 of 52 prefix–chart pairs with at least two eligible orders, reordering changed whether the model answered correctly. The eight eligible trials with four distinct predictions could not resolve which retrieval rule it used. [Reordered lookups](results/row-order.csv) · [Four candidate predictions](results/weekday-row-predictions.csv)

The project began with the month experiment of Gurnee and colleagues at Anthropic. The paper compares the weekday edit with earlier interventions on entity representations, attention keys and values, and stored prompt caches. [Primary sources and the comparisons they support](docs/related-work.md#primary-sources-for-the-weekday-experiment)

Our month experiments contribute the open-model comparisons between actual donor and recipient answers, naming-matched controls and equal-length projections. Eight distinct natural disagreements give 48 repeated readouts. [Eight cases](results/month-conflict-groups.csv) · [Month supplement](paper/late-edits.pdf) · [Original study](https://transformer-circuits.pub/2026/workspace/)

## Verify the released measurements

```sh
git clone --branch v0.1.15 https://github.com/wcook04/month-swap-study.git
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
