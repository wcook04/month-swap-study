# Evidence for the paper

## Weekday identity, row position and source color

In the fixed-order experiment, Figure 1 uses the Qwen, chart A, Thursday → Monday rows of the [weekday archive](../data/context-codes.csv). The unedited Thursday and Monday prompts end with different weekday tokens. Compare the three arms on the same name, first-chart and new-chart questions to read the nine cells of the figure.

Figure 2 and Table 2 use the [cache experiment](../results/cue-cache.csv). The runner interchanges the keys and values at the final cue only and processes the continuation from that cache. The [five-error table](../results/weekday-source-errors.csv) gives every eligible miss from the original imported edit. On chart A followed by C, both ways of mixing the natural early and late cue entries for Thursday and Monday give pink. Reversing the requested substitution changes which weekday is scored as correct.

For the naming control, select the 48 rows per intervention with question equal to `report` in the [raw cache measurements](../data/cue-cache.csv). Compare `winner_id` with `target_answer_id` before and after replacing the early entries of the imported edit. The target wins in all 48 conditions in both arms. For the two mixtures of unedited entries, compare `winner_id` with the weekday supplying the later entries. Late target entries with early source entries yield all 48 target names. Late source entries with early target entries yield all 48 source names.

Tables 1 and 3 use the [192 paired readouts](../results/weekday-cache-readouts.csv). For Table 3, group the eligible rows by question and average the change in target margin. For the matched column, keep only model, first chart, source and target combinations eligible on all four questions. There are twelve, all Qwen. To compare accuracy with agreement on the fixed charts, select all 96 rows with question equal to post_c or post_d. The replacement matches the unedited target on all 96, of which 60 give the assigned color. To find the nine changed top tokens, filter those 96 rows to cases where the imported and repaired tokens differ. Five eligible misses and two other misses become correct. In two other cases the model switches between wrong answers. The root-mean-square differences from the natural target margin are 0.021 logits for the repaired imported edit and 0.000017 for the repaired within-chart control. [Scores in all eight arms](../data/cue-cache.csv)

In Figure 3 the question, assignments and edited cache stay fixed while the row order varies. The [diagnostic trials](../results/weekday-row-predictions.csv) list the four candidate answers and the observed token. The [full summary](../results/row-order.csv) also includes trials where several candidates predict the same color.

## Which context predicted the edited answer?

Across 192 month readouts the two unedited target cues gave different answers on 48. On those cases the imported edit gave 22 donor answers, 22 recipient answers, and four other answers. Restricting to the 17 clean-eligible benchmark errors makes the donor look more predictive (12/17). The reader table shows the natural predictions and clean eligibility beside every conflict. [All conflicts](../results/context-conflicts.csv) · [Grouped audit](../results/context-audit.csv)

The [alternative-dose table](../results/alternative-doses.csv) traces the scalar naming match across the sampled grid. The [weekday experiment](../results/context-codes.csv) breaks the month/abbreviation association by assigning colors to the same written weekday in different contexts.

## The four-question evidence

Start with the [48-row prefix table](../results/transfer-failures.csv). Each row gives the four predicted tokens, clean winners, target ranks, target–source margins and deficits to the winning token. The imported change wins on 129/146 eligible branches. Every other eligible target ranks second. For successor the five deficits range from 0.065 to 0.749 logits. The [original measurements](../data/prefix-transfer.csv) retain the native donor and the individual projection controls.

In both models the first number token for an unedited *Oct* cue is *eight*. In a full-name recipient, all six imported changes targeting October also give *eight*, while within-format donors give *ten*. In an abbreviation recipient, importing a full-name change produces *ten* on five of six. The sixth gives *eleven*. Its correct answer *ten* ranks second.

The [matched experiment](../results/prefix-matching.csv) compares the lens, other-format PCA and random projected directions at two prefix-specific lengths. It also compares the imported change to an actual within-format donor dose chosen using only the target naming margin. Match availability and clean eligibility have separate denominators. [Matching code](../scripts/prefix_matching.py) · [Per-prefix doses and outputs](../data/prefix-matching.csv)

The name search found 36 matches. On 32 matched prefixes eligible for the successor question, both edits answered correctly on 28, the within-format edit alone did on three, and both missed on one. All three disagreements targeted October in full-name recipients. In Qwen’s February → October case, the imported edit put November 0.205 logits below September. The matched within-format edit put November 1.798 logits above its strongest rival. Use the plotting table to compare this with July → October, where both edits produced September. [Successor scores and match status on all 48 prefixes](../results/matched-successors.csv)

At the shorter lens length, all three directions had zero wins across 146 eligible question readouts. At the longer PCA length, PCA yielded 27 target names and 21 successors, while the lens direction yielded zero on both questions. The lens direction did yield six target holidays at that length. [Length-matched evidence](../results/prefix-matching.csv)

## Ask three questions of one edited prefix

The prompt ends in a month token before it specifies the question. The runner edits the month position and stores the key-value cache. It copies that cache before appending each of three question endings. The natural target-state patch takes the residual from a clean target-month prefix at the first block in the edit band (9 in Qwen and 12 in SmolLM2) and inserts it at the same block and position of the source run. The related controls add either the projection of the donor displacement onto the two month directions or its orthogonal remainder. These components can have different lengths. The lens-coordinate intervention runs at strength 2, either at that first block or throughout the band. Reported denominators require the clean source and target tokens to win for that question. [Summary by model, intervention and question](../results/shared-prefix.csv) · [Raw measurements](../data/shared-prefix.csv) · [Replay code](../scripts/shared_prefix.py)

The full natural target patch gives the expected target token in every clean-eligible readout. Its projection onto the fitted month plane gives none. The orthogonal remainder gives 54/56. With the strength-2 lens swap across the original band, Qwen gets one of twelve numbers and SmolLM2 gets one of six holidays. The other eligible branches miss.

| Prefix intervention | Qwen number | Qwen holiday | Qwen next | SmolLM2 number | SmolLM2 holiday | SmolLM2 next |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Natural target (full) | 12/12 | 2/2 | 12/12 | 12/12 | 6/6 | 12/12 |
| Donor displacement in the month plane | 0/12 | 0/2 | 0/12 | 0/12 | 0/6 | 0/12 |
| Donor displacement outside the month plane | 11/12 | 1/2 | 12/12 | 12/12 | 6/6 | 12/12 |
| Strength-2 lens swap across the band | 1/12 | 0/2 | 0/12 | 0/12 | 1/6 | 0/12 |

The number and successor questions admit all twelve directed pairs in both models. On the holiday branch Qwen passes the clean prompts for July and October. SmolLM2 also passes February. Both models miss the clean April holiday with this prefix format. The denominators count question-level readouts from shared edits. Across all 72 question-level comparisons, the full patch reproduces the natural target prompt’s top token in 72, the projected displacement in three and the orthogonal remainder in 67. This comparison includes clean target outputs that miss the benchmark answer. The outcomes identify which interventions carry through to the suffixes at this site. They leave the unedited pathway unresolved. [All interventions and eligibility counts](../results/shared-prefix.csv)

Eight model and swap combinations pass the clean checks on all three questions. Across those combinations, the full donor supplies all three designated tokens in 8/8 and the orthogonal remainder supplies them in 7/8. The projected donor and both lens clamps give 0/8. The complement's miss is Qwen's October → July holiday. It produces **Labor**, with **Independence** ranked second. [Raw shared-prefix measurements](../data/shared-prefix.csv)

The month-plane projection has 17–26% of the full donor displacement's length in Qwen and 10–24% in SmolLM2. Stretching it to the full donor length gives 9/56 eligible targets. Shortening the complement to the original projection length gives 1/56. Four donor-length random displacements outside the month plane give 2/224 in total. Neither rescaled donor component nor any sampled random direction gets all three answers on a fully eligible pair. These comparisons show that both length and direction matter at the tested site. [Summary by intervention and question](../results/shared-prefix.csv)

The projection leaves the source's winning token in place in 67/72 readouts but increases the target-minus-source answer margin in 69/72. The reverse ordered pair supplies the clean target's margin for the same two tokens. Across all 72, RMSE against this reference is 0.106 logits for the full donor, 0.760 for the remainder and 11.126 for the projection. The additive estimate from the two measured components gives a 0.496-logit error against the full donor, compared with 0.729 for the remainder alone. [Row-level margins and errors](../results/prefix-margins.csv)

## Change cue format and ask for the name

The four-branch run uses the same four months and both models. Read the `report` row for the full month name, each of the three function rows for its own answer, and `all_four` for joint success on a common edited cache. The `paired_clean` columns restrict comparisons to cases that pass the clean criterion in both formats. `natural_target_matches` compares to the clean recipient target's actual winner and includes benchmark misses. The PCA plane is fitted to the same four identities in the other format; it uses no recipient question outcomes. [Cue transfer summary](../results/prefix-transfer.csv) · [Individual measurements](../data/prefix-transfer.csv)

Of 38 prefixes eligible for both naming and successor, the complete cross-format change got both right on 33 and only the name right on five. At full donor length the lens projection named the target alone on three, produced its successor alone on a different three, and missed both on the remaining 32. The PCA projection got both on 19, only the name on two, and only the successor on two. On the 14 model–swap pairs eligible for both questions in both formats, the cross-format change got both right in both directions on 11. No model–swap pair qualified on all four questions in both formats. Read the `report_and_successor` rows for all four model/format panels. [Paired outcomes](../results/prefix-transfer.csv)

## Inspect the earlier October to April example

Earlier edits in Qwen give **four** and **Easter**. Adding the fitted last correction leaves **four** and changes **Easter** to **April**. Rotating the correction by −30° keeps both expected answers. [Exact prompts and outputs](../results/protocol-october-april.csv) · [All twelve angles](../results/table-2-october-april.csv)

```sh
month-swap case october-to-april --model qwen05
```

## The last correction across 24 states

The discovery panel covers two models, six selected swaps and two settings of the preceding block. The same 24 omission states each supply a half- and full-gain row. Earlier edits get both answers right in ten states. The fitted half-gain correction keeps nine, and the fitted full-gain correction keeps four. Neither fitted gain creates a correct pair when omission misses one or both. The in-plane grid finds 11 correct pairs in 336 angles from those failure states. Those successes occur in six gain rows and four underlying states. The four seeded off-plane edits per gain row succeed in 0/112 on the same failure states. [All 48 gain rows](../results/final-edit-controls.csv)

Earlier component sweeps informed the choice of pairs. The baseline-preservation controls describe the seven gain rows where omission gives both targets and the fitted edit loses only the holiday. Among those rows, 24/84 in-plane angles and 24/28 off-plane directions preserve both answers. Halving the fitted edit preserves both in five of the six losses at full gain. [Seven fitted losses and all twelve angles](../results/figure-3-repair-angles.csv)

## What else was ahead of the expected answer?

In six of the seven fitted holiday losses, the literal target-month token wins and the target holiday ranks second. Excluding the month leaves no token above the holiday. In Qwen's July → October exception, **Independence** wins, **Halloween** ranks second and **October** ranks 311th. [Holiday and successor competitor controls](../results/competitor-controls.csv)

SmolLM2 gives the clean successor for all four months. The target successor wins in zero of 144 positive-strength trials under each of two schedules. After excluding a winning target-month token, the target successor wins in 6/69 trials for the final-token schedule and 23/65 for the whole-query schedule. The source successor wins in 39/69 and 32/65, respectively. The final-token schedule holds blocks 12–24 at strength 2 and varies the last four. The whole-query schedule varies strength uniformly over the block band. Exclusion reads the saved scores with one candidate removed and leaves the forward pass unchanged. [Competitor controls](../results/competitor-controls.csv) · [Archived prompts and top-five results](../data/month-replay.json)

## Predict the margin at half gain

The margin is the target-month logit minus the target-answer logit. Start from the measured margin with the final edit omitted. Fit sine and cosine coefficients using four full-gain angles, halve both coefficients and predict all twelve angles at half gain. Across 576 predictions, the pooled squared error falls by 97.13% against predicting the omitted-state margin alone. All 48 prompt-specific curves improve on omission. The pooled root mean square error is 0.43 logits. The largest absolute error is 2.96 logits on SmolLM2's April → July number prompt at 150°. The fit tests a two-token margin on the same prompt states. A different vocabulary token can outrank both. [Full-gain fit inputs and half-gain predictions](../results/gain-predictions.csv)

The earlier within-gain analysis fits four angles and tests the other eight. Relative to the four-angle mean, pooled squared error falls by 98.4% on number prompts and 98.5% on holiday prompts. [Held-angle measurements and predictions](../results/angle-margin-predictions.csv)

## Published Claude comparison

Gurnee et al. ran separate prompts for each function using the same intervention rule. Doubling swap strength increased correct month numbers from 1/12 to 11/12 and lowered correct holidays from 12/12 to 6/12. Four to six swap directions must have gained the number and lost the holiday. At the same time, joint number-and-holiday success rose from one direction to five or six. The four published double-strength marginals permit zero to six all-four successes. The appendix supplies original-strength swap identities and ranks. The summary figure supplies only marginal counts for double strength. [Original experimental protocol](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) · [All four Claude counts](../results/table-1-month-counts.csv) · [Count extraction](../src/month_swap/published.py)

## Match the same settings across rewordings

Five of the seven original failures repeat under both rewordings. Every row below keeps the target number after the rotation chosen on the original prompts. The two holiday misses occur on different rows.

| Model and swap | Gain | Frozen angle | Main holiday | Major holiday |
| --- | ---: | ---: | --- | --- |
| Qwen October → April | 0.5 | 330° | Easter ✓ | Easter ✓ |
| Qwen October → April | 1 | 330° | Easter ✓ | Cin |
| SmolLM2 February → July | 1 | 270° | Independence ✓ | Independence ✓ |
| SmolLM2 April → July | 1 | 60° | Independence ✓ | Independence ✓ |
| SmolLM2 October → July | 1 | 30° | July | Independence ✓ |

Across all seven original settings the chosen angle gives both targets on both rewordings in four cases. Omission does so in five. Within the five recurring failures, the chosen angle works on both rewordings in three cases, and its mirror works in zero. The original worked examples and final question tokens are fixed. The displacement is recomputed for each prompt. [All 21 setting and wording rows](../results/table-3-wording-transfer.csv)

## Fixed strengths on additional months and functions

July → February shows a selective loss in both models when the last four blocks move from 2 / 2 to 3 / 1. Across four additional months, only November and December pass both clean questions in both models, giving two eligible directions. Neither the 2 / 2 → 3 / 1 nor the 3 / 2 → 2 / 3 comparison reproduces the shared loss there. In December → November at 2 / 2, both models give **eleven / Thanksgiving**. At 3 / 1, Qwen gives **November / November**, and SmolLM2 gives **eleven / November**. The new prompts use the original benchmark months as examples. The example orders were screened on SmolLM2 and frozen for Qwen. Inspect both models with `month-swap case december-to-november`. [Eligibility and comparisons](../src/month_swap/report.py) · [Prompt selection](../src/month_swap/replay.py)

For SmolLM2's February → July swap, lowering strength in the last four blocks from 2 to 1.25 retains **seven**, recovers **Independence** and replaces **summer** with **winter**. Both settings get two of four functions right. [Eight answer rows](../results/figure-5-four-answers.csv)

[Paper](../paper/month-swaps.pdf) · [Reproduction commands](../REPRODUCE.md) · [Research context](related-work.md)
