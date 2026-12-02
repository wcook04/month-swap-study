# Evidence by figure and table

## Figure data

| Main paper | Records to inspect |
| --- | --- |
| Figure 1. An abbreviation-derived change applied to a full name | The Qwen full-name July → October row in [four outcomes per prefix](transfer-failures.csv) gives October, eight, Labor and September. The [four-question archive](../data/prefix-transfer.csv) includes the unedited and full-donor controls. |
| Protocol 1. Matching Qwen’s February → October edit | The full-name February → October row of the [plotting table](matched-successors.csv) gives the within-format dose, both name margins and both successor tokens. |
| Figure 2. All five missed successors | Select the [imported prefix rows](transfer-failures.csv) with clean-eligible name and successor, a winning target name, and a missed successor. The plot uses each successor's deficit to the winning token. |
| Figure 3. Successor scores after matching the name | The [48-row plotting table](matched-successors.csv) puts both doses’ name margins, successor tokens, ranks and margins on one row per prefix. Filter to `plotted=True` to obtain the points, or open the [raw dose search](../data/prefix-matching.csv). |
| Table 1. Equal-length directions | The [matching summary](prefix-matching.csv) gives wins for all three directions at each length. The [analysis script](../scripts/paper_tables.py) computes the median naming margins from the individual scores. |

The [matching summary](prefix-matching.csv) reports the two models and cue formats separately and pooled. It keeps the number of eligible cases, measured cases and jointly comparable cases for each readout. Use the paired cells for a same-prefix comparison between imported and matched within-format changes. The [supplement](../paper/late-edits.pdf) contains the earlier final-question-token protocol and held-gain plot. [Late-edit rankings](competitor-controls.csv) · [Held-gain predictions](gain-predictions.csv)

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
