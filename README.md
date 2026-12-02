# Saying April When the Answer Is Easter

[Read the paper (PDF)](https://raw.githubusercontent.com/wcook04/month-swap-study/v0.1.4/paper/month-swaps.pdf) · [Figure and table data](results/README.md#figure-data) · [Evidence by claim](docs/evidence.md) · [Reproduction guide](REPRODUCE.md)

In Qwen2.5-0.5B, an internal October → April edit can make the model say **four** when asked for the month number and **April** when asked for the holiday. Earlier edits alone gave **four** and **Easter**. With the final edit applied, *Easter* still ranked second. We ask when the target month name displaces the expected answer and whether one edit can change the answers to several questions asked of the same state.

| October → April in Qwen | Month number | Holiday |
| --- | --- | --- |
| Unedited model | ten | Halloween |
| Earlier edits only | four | Easter |
| Add the fitted last correction | four | April |
| Rotate that correction by −30° | four | Easter |

The correction uses directions fitted to month-name tokens with the Jacobian lens. Each question has its own displacement. Within a question, the rotation keeps the length of the fitted correction. [Exact queries, outputs and edit lengths](results/protocol-october-april.csv) · [All twelve angles](results/table-2-october-april.csv)

## Three questions, one edited prefix

We edited the month token in a common prefix before appending any question. The same edited prefix served separate number, holiday and successor questions. Replacing its month-token activation with the natural target activation reproduced the target prompt's top token on all 72 comparisons, including cases where the clean target itself missed the benchmark answer. [Raw branch measurements](data/shared-prefix.csv)

The full activation patch gave the designated answer on all 56 readouts where the clean source and target prompts both passed. The part of the donor displacement in the fitted month plane gave 0/56. Its orthogonal remainder gave 54/56. At the full donor's length, the in-plane displacement gave 9/56 and four seeded off-plane directions gave 2/224 between them. [Shared-prefix results](results/shared-prefix.csv) · [Replay code](scripts/shared_prefix.py)

## What the late edits show

- **One competing token explains six of seven fitted holiday losses.** Removing the literal target-month token from the saved ranking leaves no token above the expected answer in those six cases. SmolLM2's next-month task behaves differently. When the target month itself wins, excluding it exposes the target successor in 6/69 positive-dose trials with final-token editing and 23/65 with whole-query editing. Each schedule has 144 positive-dose trials. [Competitor controls](results/competitor-controls.csv)
- **The fitted correction can undo an earlier success.** The discovery panel has 24 model, swap and preceding-block combinations, each tested at two gains. Earlier edits give both target answers in ten. The fitted correction preserves nine at half gain and four at full gain. Among the other 14 combinations, the in-plane search finds joint success in four. No sampled off-plane edit does. [All 48 gain rows](results/final-edit-controls.csv)
- **Four full-gain measurements predict the half-gain margin.** For the difference between the target-month and answer logits, the predictions reduce pooled squared error by 97.13% against the omitted-state baseline across 576 half-gain observations. The root mean square error is 0.43 logits. [Fit inputs and predictions](results/gain-predictions.csv)

Gurnee et al. supplied the Jacobian lens and the original Claude task. Their published counts imply that doubling the swap strength gained the number and lost the holiday on four to six of the twelve month directions. Joint number-and-holiday success also rose from one direction to five or six. [Original experiment, Figure 19](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) · [All four Claude functions](results/table-1-month-counts.csv)

## Verify in a fresh clone

Run at the repository root with Python 3.12 or later.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python scripts/competitor_controls.py --check
python scripts/gain_predictions.py --check
python scripts/shared_prefix.py
```

The first two commands after installation recompute the competitor and half-gain tables. The last summarizes the saved shared-prefix runs. Add `--check` to verify the saved summary. These checks use the measurements in the clone. The [reproduction guide](REPRODUCE.md) covers rerunning the models on CPU and building the paper.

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
| [scripts/](scripts/) and [tests/](tests/) | Shared-prefix replay, table builders, layout checks and tests. |

## AI disclosure

OpenAI Codex assisted with implementing and running the experiments, analyzing the saved measurements, checking sources, and drafting and revising the paper and repository documentation.

## Citation and data credit

Cite Will Cook’s *Saying April When the Answer Is Easter* for the paired analyses and open-model controls. Credit Gurnee et al. for the Jacobian lens, prompts and Claude measurements. The companion notes identify the authors of each experiment and dataset. Original code is Apache-2.0. The Circuit-Diff table is CC BY 4.0. [Citation metadata](CITATION.cff) · [Source credits and terms](NOTICE) · [Code license](LICENSE)
