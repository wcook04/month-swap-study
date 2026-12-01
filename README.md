# When Month Swaps Keep the Number and Lose the Holiday

A short research paper and CPU replay of the month-swap experiment in Anthropic’s *Verbalizable Representations Form a Global Workspace in Language Models*. In one Qwen experiment, twelve directions of the same-size edit all returned **four** for April’s month number, while the holiday answer changed from **April** to **Halloween**, **Cin**, and **Easter**.

**[Read the paper](paper/month-swaps.pdf)** · [Inspect the evidence](EVIDENCE.md) · [Reproduce the results](REPRODUCE.md) · [Sources and credit](NOTICE) · [Research context](RESEARCH-NOTES.md)

## What the evidence shows

| Evidence | Result |
| --- | --- |
| Anthropic’s published Claude counts | Doubling strength raised correct month numbers from 1/12 to 11/12 and lowered correct holidays from 12/12 to 6/12. Between four and six of the same directions must have changed in both ways. |
| Qwen2.5-0.5B and SmolLM2-360M | All seven selected settings that lost the holiday under the fitted edit had a fixed-size rotation that restored both answers. The six swap directions were selected using earlier component tests. |
| Two revised wordings | A recovery angle chosen using only the original wording repaired 4/5 reproduced failures in each wording. The same five settings repeated the failure on both wordings. Three recovered in both, versus zero with the mirror. |
| Four additional months | November and December gave the two directions with correct unedited answers in both models. Neither preselected fixed-contrast comparison showed a shared split on those directions. |

The first row comes from Claude’s published results. The remaining interventions ran on small open models with worked examples. See [Anthropic’s original experiment](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) and the [archived CPU measurements](data/month-replay.json).

## Verify in a fresh clone

Run from the repository root with Python 3.12 or later.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
month-swap report
python -m unittest discover -s tests
python scripts/check_layout.py
```

The report prints the Claude bounds, the discovery and rewording counts, and the additional-month results. Use <code>month-swap case october-to-april</code> for the 12-angle witness with exact prompts, readouts and measured norms. The report uses the checked-in data and an ordinary Python installation. Model downloads and CPU replay are covered in [REPRODUCE.md](REPRODUCE.md).

## Companion factual-swap analysis

A [separate 206-case analysis](paper/fact-control.md) checks whether a
cross-model swap still works after removing its first-order effect on the
clean donor and original answer tokens. The release includes the measured
vectors and a standard-library audit. Run <code>month-swap fact-control</code>.

## Repository map

| Path | Content |
| --- | --- |
| [paper/](paper/) | Paper, bibliography and generated tables. |
| [data/](data/) | SHA-256-pinned CPU measurements and derived published Claude counts. |
| [src/month_swap/](src/month_swap/) | Published-data analysis, report CLI, pinned inputs and CPU replay. |
| [tests/](tests/) | Checks for the count bound, selected angles, same-size controls and failed transfer. |

If you reuse the replay, cite this study via [CITATION.cff](CITATION.cff) and credit [Gurnee et al.](https://arxiv.org/abs/2607.15495) for the method, protocol and published Claude experiment. Code and original contributions use the [Apache 2.0 license](LICENSE). [NOTICE](NOTICE) lists the upstream sources and terms.
