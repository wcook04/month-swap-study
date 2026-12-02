# What happens to the other answer in Circuit-Diff?

Edward G. Friedman and Xiangchen Song edited factual associations in Gemma 2 2B and measured how patching selected features moved the scores of the new and original answers. Their public dose table contains 6,216 measurements across 12 edits. We checked how often both answers reached their respective reference values on the same intervention. [Paper](https://arxiv.org/abs/2609.23892v1) · [Experiment code](https://github.com/edwardF8/Circuit-Diff/tree/01a0b284e317c3ac3be7b43954327686bd2721b7) · [Pinned source table](https://huggingface.co/datasets/edwardF8/Circuit-Diff-paper-data/blob/a204fe9bd9b7a927c94ca0b4fd49163fb4ac1637/tables/score-ablation/bands_pooled.csv)

Each recovery ratio measures the fraction of the change in centered logit from the clean reference to the clean target for that answer. A ratio of 1 reaches the target, and a negative ratio means movement in the opposite direction. The primary readout is the new answer in arms 1 and 2 and the original answer in arm 3.

## Paired result

We selected top-ranked groups, nonzero patch multipliers, KL divergence at most one nat and primary recovery of at least 1. Of 432 top-ranked configurations, 64 contained a qualifying dose. The 115 qualifying rows break down as follows.

| Intervention | Doses reaching primary target | Other answer moved away |
| --- | ---: | ---: |
| Install appeared features in the base model | 62 | 62 |
| Suppress appeared features in the edited model | 10 | 10 |
| Suppress disappeared features in the base model | 43 | 43 |

The denominator counts measured doses. Several doses use the same edit and group of features. KL is measured on the edited prompt and includes intended changes in the output distribution.

## The exception outside the top-ranked groups

Across all group types, exactly one nonzero dose under the same KL ceiling recovered both answers. In edit `cf3492`, a random group of 86 features had new- and old-answer ratios of 2.17 and 1.72 at multiplier 8 (KL 0.307). For the same edit, arm and group size, the best primary score of the top-ranked group within the ceiling was 6.06, with an old-answer ratio of −12.11 at multiplier 2 (KL 0.624). These are lines 3262 and 3269 of the original CSV, counting the header as line 1. [Included source table](../data/circuit-diff-doses.csv)

## Reproduce

From the repository root after installation, run `month-swap circuit-diff`. The command verifies the source checksum, applies the filters to all rows and prints the per-arm counts and the joint-recovery row. The upstream table is reproduced unchanged under CC BY 4.0. This analysis uses the authors’ recorded model outputs. [Source attribution](../NOTICE) · [Filter implementation](../src/month_swap/circuit_diff.py)
