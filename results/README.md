# Evidence by figure and table

## Figure data

| Main paper | Records to inspect |
| --- | --- |
| Figure 1. Naming Monday and answering with Thursday’s color | In the [fixed-order measurements](../data/context-codes.csv), select Qwen, first chart A, Thursday → Monday. Compare naming, first-chart and late chart C rows across the no-edit, clean-target and imported arms. The chart definitions are in the [prompt builder](../scripts/context_codes.py). |
| Figure 2. Changing the early cue entries | The [five original errors](weekday-source-errors.csv) show the tokens and margins before and after replacement. The [raw cache experiment](../data/cue-cache.csv) includes all four branches from each mixed cache. |
| Figure 3. Four predictions for a reordered chart | The [compact reader table](weekday-row-predictions.csv) gives every imported lookup with four distinct candidates, including clean failures. The [raw archive](../data/row-order.csv) covers all arms and orders. |
| Table 1. Assigned color and agreement with the unedited target | The [cache archive](../data/cue-cache.csv) gives the winning token ID, assigned color ID and natural target’s winning token ID for each intervention. The [paired readouts](weekday-cache-readouts.csv) show the corresponding words. The [cache comparison](cue-cache.csv) gives all 96 margin pairs for each edit discussed beside Table 1. |
| Table 2. Crossing early and later cue entries | The [96 paired lookup records](cue-cache.csv) contain all cache conditions. For this table, select the 40 eligible lookups and compare the all-source, all-target and two mixed caches constructed entirely from unedited runs. Table 1 gives the separate comparison that retains the cross-chart edit’s higher-layer entries. |
| Table 3. Naming and color margins before and after cache replacement | The [paired readouts](weekday-cache-readouts.csv) give the natural target, imported edit and repaired edit for each of 48 prefixes and four questions. For the matched column, select edit conditions eligible on all four questions. Use the natural-match flags for agreement with the target prompt, including its mistakes. |

To check the reversal comparison on page 4, filter the Table 2 records to `eligible_late = 1`. Pair each substitution with its reverse under the same model, first chart and question. Compare the columns `source_early_target_late_late_token` and `target_early_source_late_late_token` with `target_answer` and `source_answer`. In 15 of the 20 pairs each hybrid returns the color associated with its later entries. In five pairs both hybrids return the same color.

The [reordered-chart summary](row-order.csv) reports coverage, competing predictions and comparisons across different row orders on the same edited cache. The [eight month-format disagreements](month-conflict-groups.csv) group the [48 repeated readouts](context-conflicts.csv) by model, target month and question.

## Month-swap supplement

The [supplement](../paper/late-edits.pdf) covers three earlier experiments. The [original matching records](../data/prefix-matching.csv) and [alternative doses](alternative-doses.csv) show how a matched name can give different successors. The [matching summary](prefix-matching.csv) and [context audit](context-audit.csv) give the equal-length comparisons. The [competitor controls](competitor-controls.csv) and [held-gain predictions](gain-predictions.csv) provide the late-edit figure data.

## Shared prefix

The raw archive contains 864 rows covering two models, twelve directed swaps, twelve intervention conditions and three questions. Each row records the model revision, the edit-band start and last block touched, source and target answer IDs, the winning token, the target rank, the full and projected donor norms, and the target-minus-source logit margin. The clean source and target flags indicate whether to include the pair in the per-question eligible count. The [summary](shared-prefix.csv) shows wins out of all twelve pairs and wins out of the eligible pairs for each model, intervention and question. The natural-target match count compares the winning token to the clean target prefix's top token, including occasions when that token misses the benchmark label. `python scripts/shared_prefix.py --check` verifies the archive's SHA-256 and rebuilds the summary in memory. [Raw archive](../data/shared-prefix.csv)

## Companion month measurements

The filenames below preserve the data links from earlier releases. The [reproduction guide](../REPRODUCE.md) gives archive checks and CPU replay commands.

| Data | What to inspect |
| --- | --- |
| [Claude function counts](table-1-month-counts.csv) | Four functions. Each count covers the same twelve ordered swaps at both strengths. The published double-strength values are totals. |
| [October → April angle sweep](table-2-october-april.csv) | One row per rotation. Compare the holiday output and April-minus-Easter logit margin while the number remains four. |
| [Strength sweeps](figure-2-strengths.csv) | Twenty-six model–strength rows. Each count covers twelve directed swaps. |
| [Angles in the seven fitted holiday losses](figure-3-repair-angles.csv) | Eighty-four paired outputs. Earlier edits give both targets in each setting. The fitted last correction retains only the number. |
| [Rewording transfer](table-3-wording-transfer.csv) | Seven settings across three wordings. Five repeat the original failure on both rewordings. The original wording selects the angle. |
| [Four-question comparison](figure-5-four-answers.csv) | Eight answers from SmolLM2's February → July swap at late strengths 2 and 1.25. |
| [Held-angle margin fits](angle-margin-predictions.csv) | One curve per model, swap, preceding-block setting, gain and prompt. The four cardinal angles fit each curve. The other eight test it within the same gain. |

## Final-edit controls and margin predictions

[Final-edit controls](final-edit-controls.csv) has one row per model, swap, preceding-block setting and gain. The `omitted` column repeats at both gains in each state. The four `grid_` columns count outcomes at all twelve angles. The next two columns count joint successes among two perpendicular in-plane controls and four seeded off-plane controls. Blank half-gain and rewording cells indicate conditions without a recorded comparison.

[Gain predictions](gain-predictions.csv) reports the target-month logit minus the target-answer logit. For each prompt, it fits sine and cosine coefficients from the four full-gain cardinal angles with the intercept fixed to the omitted-state margin. It halves the coefficients and predicts all twelve half-gain values. `python scripts/gain_predictions.py --check` checks the table and prints pooled and per-curve errors.

[Competitor controls](competitor-controls.csv) excludes the literal leading-space, title-case target-month token. The holiday rows use archived full-vocabulary ranks. Successor rows use the recorded top five. Rank fields can be blank when a token falls outside the saved top five. Both schedules include clean source and target rows. In the final-token schedule, zero late strength leaves the early edits in place. `python scripts/competitor_controls.py --check` prints the counts by schedule and dose.

## Month angles

[month-angles.csv](month-angles.csv) contains one row per pair of prompts. The 600 discovery rows cover 24 model, swap and preceding-block combinations, each with one omission and 12 angles at two gains. The 126 wording rows include the original wording anchors and the two rewordings tested at the selected angles.

For the complete October → April sweep shown in the paper, select `discovery`, `Qwen/Qwen2.5-0.5B`, `october-to-april`, background mask 4 and gain 1. The two output columns give the greedy readouts. Target rank 1 means the expected token was top-ranked. Each norm measures the injected displacement for that question.

Mask 0 uses strengths 2 / 2 in the preceding block. Mask 4 uses 2.25 / 1.75 there. Angle 0 is the fitted edit. A row marked `omitted` uses zero final gain. In the transfer panel, `frozen` marks the angle selected on the original wording and `mirror` marks its opposite signed angle. `starting_main` and `counting_major` label the rewordings. [Matched settings](../docs/evidence.md#match-the-same-settings-across-rewordings)

## Factual swaps

[fact-cases.csv](fact-cases.csv) contains one row for each of Parfenov’s 206 directed Qwen → SmolLM2 cases. The subject names and `published_rotation_donor_hit` come from [Parfenov’s original results](../data/parfenov-qwen05-to-smol360.json). Compare that flag with `full_donor_hit` to find the eleven disagreements. Each of our interventions has two columns. A donor hit of 1 means the greedy prefix matches the full donor answer. The first-token column gives the decoded token using Python string notation so that whitespace remains visible. For a multi-token answer, the hit flag tests more than the first token.

Filter `full_donor_hit` to 1 to get the 59 successful full swaps. Of these, 24 have `answer_orthogonal_donor_hit` equal to 1. The corresponding random column is zero throughout. The [companion](../case-studies/fact-control.md) explains how the four edits were constructed. Case IDs also index the [released vectors and outcome records](../data/fact-control.json).

The month-angle and factual-swap tables are generated from SHA-256-checked archives. Run `python scripts/reader_tables.py --check` to compare both CSVs byte for byte.
