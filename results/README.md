# Case tables

## Paper tables

| Paper table | Download or inspect | How to read the rows |
| --- | --- | --- |
| 1. Claude month swaps | [Function counts](table-1-month-counts.csv) | One row per function, with the same twelve directions at both strengths. The published double-strength counts are totals. |
| 2. October → April in Qwen | [All twelve angles](table-2-october-april.csv) | One row per rotation. Compare the holiday output and the April-minus-Easter logit margin while the number remains four. Norms are measured separately for the two prompts. |
| Rewording data for Figure 4 | [Seven settings × three wordings](table-3-wording-transfer.csv) | Match model, swap, background mask and gain across wordings. Count a repair only when the omission-to-fitted failure repeats and the rotated edit gets both answers right. The original wording selected the angles. |

## Figure data

| Figure | Rows | What to inspect |
| --- | --- | --- |
| 1. October → April | [12 paired answers](table-2-october-april.csv) | The [prompt and control rows](protocol-october-april.csv) give both clean answers, earlier edits only, and the two alternative final edits. The twelve rows extend that example to the full rotation. |
| 2. Edit strength | [26 model–strength pairs](figure-2-strengths.csv) | Each count covers twelve directed swaps with the indicated worked examples. |
| 3. Repair angles | [84 paired answers](figure-3-repair-angles.csv) | Seven settings × twelve angles. A white dot identifies the angle carried into Figure 4. Each setting had both answers correct with the last edit omitted and only the number correct at the fitted angle. |
| 4. Rewording | [21 setting–wording pairs](table-3-wording-transfer.csv) | Start with all seven. Five repeat the original failure under both rewordings. Match their rows to see which angles worked twice. |
| 5. Four questions | [8 answers](figure-5-four-answers.csv) | Compare the answer and correctness for each question at late strengths 2 and 1.25. |

Protocol 1 and Figures 1 and 4A share the [six Qwen prompt records](protocol-october-april.csv). Each has the final query, final token ID, clean source answer, target answer and the four intervention outputs and norms. The protocol CSV uses the full-gain October → April setting.

The dot diagram beside Table 1 shows two possible assignments consistent with the [Claude totals](table-1-month-counts.csv). Each pair of rows illustrates an endpoint of the bound. The columns stand for unnamed swaps.

Run `python scripts/paper_tables.py --check` to verify the CSVs, typeset tables and figure inputs against the measurement archive. The [reproduction guide](../REPRODUCE.md) also covers running the interventions on CPU.

## Final-edit controls and margin predictions

[Final-edit controls](final-edit-controls.csv) has one row for each of the 48 model, swap, preceding-block and gain settings. Read `omitted` and `fitted` first. The four `grid_` columns count all twelve tested angles. The next two columns count joint successes among two perpendicular in-plane controls and four seeded off-plane controls. A blank half-gain or rewording cell means the corresponding condition was not measured. Both gains of a tested swap and preceding-block setting use the angle selected on the original prompts at the selection gain.

[Angle-margin predictions](angle-margin-predictions.csv) contains two prompts × 48 settings × 12 angles. The observed margin subtracts the target-answer logit from the target-month logit. At the four cardinal angles, `subset=fit`. Compare the two prediction columns against the observed margin on the eight `subset=test` rows per curve. Table 2 plots the full-gain Qwen holiday example for October → April with background mask 4. Run `python scripts/angle_controls.py --check` to regenerate both tables in memory, compare them byte for byte and print the pooled errors.

## Month angles

[month-angles.csv](month-angles.csv) contains one row per pair of prompts. The 600 discovery rows cover 24 model/swap/background combinations, each with one omission and 12 angles at two gains. The 126 wording rows include the original wording anchors and the two paraphrases tested at the selected angles.

To reproduce Table 2 visually, select `discovery`, `Qwen/Qwen2.5-0.5B`, `october-to-april`, background mask 4 and gain 1. The twelve rows give the complete sweep. The two output columns give the greedy readouts. Target rank 1 means the expected first token won. Each norm measures the injected displacement for that question.

Mask 0 uses source and target strengths 2 / 2 in the preceding block. Mask 4 uses 2.25 / 1.75 there. Earlier blocks are held fixed within a sweep. Angle 0 is the fitted edit. The `omitted` row sets final gain to zero. In the transfer panel the `edit` column marks the angle selected on the original prompt (`frozen`) and the equal-size rotation in the opposite direction (`mirror`). In the transfer panel, `starting_main` and `counting_major` label the two paraphrases. The [matched-settings table](../docs/evidence.md#match-the-same-settings-across-rewordings) identifies the frozen angles. Exact prompts and token scores are available with `month-swap case october-to-april --model qwen05`.

## Factual swaps

[fact-cases.csv](fact-cases.csv) contains one row for each of Parfenov’s 206 directed Qwen → SmolLM2 cases. The subject names and `published_rotation_donor_hit` come from [Parfenov’s original results](../data/parfenov-qwen05-to-smol360.json). Compare that flag with `full_donor_hit` to find the eleven disagreements. Each of our interventions has two columns. A donor hit of 1 means the greedy prefix matches the full donor answer. The first-token column gives the decoded token using Python string notation so that whitespace remains visible. For a multi-token answer, the hit flag tests more than the first token.

Filter `full_donor_hit` to 1 to get the 59 successful full swaps. Of these, 24 have `answer_orthogonal_donor_hit` equal to 1. The corresponding random column is zero throughout. The [companion](../case-studies/fact-control.md) explains how the four edits were constructed. Case IDs also index the [released vectors and outcome records](../data/fact-control.json).

Both tables are generated from the SHA-256-checked archives. Run `python scripts/reader_tables.py --check` to compare the CSVs byte for byte.
