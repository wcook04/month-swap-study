# When Month Swaps Keep the Number and Lose the Holiday

[Read the paper (PDF)](https://raw.githubusercontent.com/wcook04/month-swap-study/v0.1.3/paper/month-swaps.pdf) · [Figure data](results/README.md#figure-data) · [Evidence by claim](docs/evidence.md) · [Reproduction guide](REPRODUCE.md)

If a language model treats October as April, does it change **both** the month number and the holiday? Gurnee et al. introduced the Jacobian lens and tested month swaps in Claude. We use their published counts to bound how often the two answers diverged. We then change the direction of the final edit in Qwen2.5-0.5B and SmolLM2-360M and record what each model actually says. [Original experiment, Figure 19](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary)

## One swap, two questions

In Qwen’s October → April swap, the target answers are **four** and **Easter**. Earlier edits stay fixed. Within each question, the last edit has the same length at every angle. These are all twelve angles tested at full gain with the preceding block set to 2.25 / 1.75.

| Angle of the last edit | Month-number output | Holiday output |
| --- | --- | --- |
| 0°, 30°, 60°, 90°, 120° | four | April |
| 150°, 180°, 210° | four | Halloween |
| 240°, 270°, 300° | four | Cin |
| 330° | four | Easter |

“Cin” is the model’s recorded output. The [726 paired measurements](results/month-angles.csv) include incorrect answers, target ranks and edit lengths for each prompt. [Column definitions](results/README.md#month-angles)

## What the evidence shows

| Whose experiment? | What we found | Inspect |
| --- | --- | --- |
| Gurnee et al.’s Claude experiment | Doubling strength raised correct numbers from 1/12 to 11/12 and lowered correct holidays from 12/12 to 6/12. At least four and at most six directions gained the number and lost the holiday. Yet the count getting both answers right rose from one to five or six of the twelve. | [Figure 19 counts](results/table-1-month-counts.csv) · [Derivation in §2](paper/month-swaps.pdf) |
| Our interventions on the two open models | Omitting the last edit gave both answers in 20 of 48 settings. Adding the fitted edit lost the holiday in seven. Halving the edit preserved both answers in 5/6 eligible cases, and equal-length directions outside the fitted plane preserved both in 24/28 trials. | [Matched controls](results/final-edit-controls.csv) · [Angle measurements](results/month-angles.csv) |
| Our fit to the token scores | For each question in each sweep, four angles estimated a sinusoidal curve. On the eight held-out angles it reduced squared error relative to a constant by 98.4% for number prompts and 98.5% for holidays. The outcome is a two-token score difference. | [Measurements, fit and held-out predictions](results/angle-margin-predictions.csv) |
| Our transfer tests | The same five failures repeated under both paraphrases. An angle chosen on the original wording repaired three under both. The mirror repaired zero under both. A separate test of fixed strengths found no shared split on the two eligible additional-month directions. | [Matched settings and misses](docs/evidence.md#match-the-same-settings-across-rewordings) |

## Companion factual-swap analysis

- **Cross-model factual swaps.** Cheng et al. introduced the alignment method, and Parfenov released the small-model replication on CounterFact. Parfenov’s rotation yielded 66/206 donor answers, and our CPU replay yielded 59/206. Our control asks which of our successful swaps survive after removing the component along the two clean answer gradients. The remainder kept 24/59 donor answers. An equal-length random control kept 0/59. [Worked case and method](case-studies/fact-control.md) · [All 206 cases](results/fact-cases.csv)
- **Circuit-Diff dose reanalysis.** Friedman and Song released both answer scores for each feature intervention. We checked the two scores on the same row. At nonzero strength and KL ≤ 1 nat, 115 top-ranked doses reached the primary recovery target. In all 115, the other answer moved away from its own target. One random group recovered both. [Filter, exception and source rows](case-studies/circuit-diff.md)

The [research notes](docs/related-work.md) place these studies alongside the earlier experiments, including failed transfers and analyses available only in the original authors’ releases.

## Verify in a fresh clone

Run at the repository root with Python 3.12 or later.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
month-swap report
python scripts/angle_controls.py --check
month-swap fact-control --case qwen05_to_smol360:76
month-swap circuit-diff
```

The first command after installation prints `Both paraphrases: frozen 3/5, mirror 0/5 among the same repeated failures.` All four checks run on the included measurements. The [reproduction guide](REPRODUCE.md) also covers downloading the original figure data, running new month interventions on CPU and rebuilding the paper.

## Repository map

| Directory | What to open there |
| --- | --- |
| [paper/](paper/) | The PDF, LaTeX manuscript, references, editable vector figures in [figures/](paper/figures/) and generated tables. |
| [results/](results/README.md) | The rows behind the paper’s figures and tables, plus the full month and factual-swap CSVs. |
| [data/](data/) | Archived measurements, upstream tables and their SHA-256 checksums. |
| [case-studies/](case-studies/) | The factual-swap control and the Circuit-Diff reanalysis, each with its own command. |
| [docs/](docs/) | A claim-by-claim evidence guide and notes on prior work. |
| [src/month_swap/](src/month_swap/) | The installed report and CPU replay commands. |
| [scripts/](scripts/) and [tests/](tests/) | Table builders, layout checks and tests of the reported results. |

## AI disclosure

OpenAI Codex assisted with implementing and running the experiments, analyzing the saved measurements, checking sources, and drafting and revising the paper and repository documentation.

## Citation and data credit

Cite Will Cook’s *When Month Swaps Keep the Number and Lose the Holiday* for the paired analyses and open-model controls. Credit Gurnee et al. for the Jacobian lens, prompts and Claude measurements. The companion notes identify the authors of each experiment and dataset. Original code is Apache-2.0. The Circuit-Diff table is CC BY 4.0. [Citation metadata](CITATION.cff) · [Source credits and terms](NOTICE) · [Code license](LICENSE)
