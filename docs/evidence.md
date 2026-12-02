# Evidence for the paper

Start with **October → April**. In Qwen, all twelve tested angles give the
number **four** at full gain with the preceding block at 2.25 / 1.75. The
holiday changes from **April** to **Halloween**, **Cin**, and **Easter**.
The same case file gives the exact prompts, applied norms, token ranks and
late-block controls.

```sh
month-swap case october-to-april --model qwen05
month-swap report --json
```

For a spreadsheet view, open the [paired angle rows](../results/month-angles.csv).
[Reading the columns](../results/README.md#month-angles) gives the exact filters
for this example. Table 1 uses the [published count pairs](../results/table-1-month-counts.csv). Table 2 joins the [twelve Qwen outputs](../results/table-2-october-april.csv) to the [four-angle fit](../results/angle-margin-predictions.csv). Figure 4 follows the [same settings across wordings](../results/table-3-wording-transfer.csv). The [figure data index](../results/README.md#figure-data) maps each figure to its measurements.

## Results in order

| Question | Best case or result | Where to check it |
| --- | --- | --- |
| Does doubling strength improve all functions together? | The Claude totals imply 4–6 directions gained the number and lost the holiday. Joint successes increased from one to five or six. | [Published counts](../data/published-counts.json) and [Figure 19](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary). The figure gives totals at double strength. |
| Where can the holiday change? | SmolLM2 July → February at strength 3 gives **two / Valentine** through block 27 and **two / February** including block 28. | <code>month-swap case july-to-february --model smol360</code>, under the dose curves. |
| Does the length of the edit account for the loss? | In the seven fitted failures, halving the edit worked in 5/6 eligible settings. Perpendicular in-plane edits preserved both answers in 5/14 trials. Equal-length off-plane controls preserved both in 24/28. | [All 48 settings and comparison arms](../results/final-edit-controls.csv). Counts reuse settings across directions. |
| Can direction restore the holiday? | On the selected panel, 7/7 fitted losses had a recovery angle. Across all 48 sweeps, ten varied holiday correctness while keeping the number correct at every angle. | <code>month-swap case october-to-april</code> returns the discovery and rewording panels. |
| Does an angle carry to altered wording? | The angle fixed on the original wording repairs 4/5 on either paraphrase and 3/5 under both. Mirrored angles repair 0/5 under both. | <code>open_models.wordings</code> in the report and <code>month-swap reproduce</code> for a fresh CPU check. |
| What happens when we add another function? | SmolLM2 February → July at late strength 2 → 1.25 keeps **seven**, recovers **Independence**, and loses **summer** to **winter**. Both settings score 2/4. | <code>four_function_witness</code> in the report and <code>month-swap case february-to-july --model smol360</code>. |
| Does the same setting carry to new months? | July → February showed the same fixed-contrast split in both models. Across the additional months, two directions passed the unedited checks in both models and neither showed a shared split at the preselected settings. | <code>month-swap case december-to-november</code> shows the full strength grids and final-block tests. |

Across all 48 sweeps, a sine and cosine fitted on four angles closely predict the target-month minus target-answer logit difference on the eight other angles. Pooling squared errors over 384 held angles per question gives a 98.4% reduction for number prompts and 98.5% for holidays relative to predicting the four-angle mean. [Fit and test rows](../results/angle-margin-predictions.csv)

## Match the same settings across rewordings

Five of the seven original failures repeated under both rewordings.
Every row below keeps the target number after the frozen rotation.
The two failures occur on different rows.

| Model and swap | Gain | Frozen angle | Main holiday | Major holiday |
| --- | ---: | ---: | --- | --- |
| Qwen October → April | 0.5 | 330° | Easter ✓ | Easter ✓ |
| Qwen October → April | 1 | 330° | Easter ✓ | Cin |
| SmolLM2 February → July | 1 | 270° | Independence ✓ | Independence ✓ |
| SmolLM2 April → July | 1 | 60° | Independence ✓ | Independence ✓ |
| SmolLM2 October → July | 1 | 30° | July | Independence ✓ |

The other two settings, Qwen February → April and July → October, lost the
correct pair upon omission after rewording. The report keeps their exact
answers so the comparison denominator can be checked. See
<code>open_models.wording_settings</code> for every fitted, omitted, frozen
and mirror readout, and <code>open_models.joint_paraphrase_recovery</code>
for the matched result.

Direction can also do harm. Among 13 sweeps with both answers correct at
omission and at the fitted angle, six contained a same-size rotation that
kept the number and lost the holiday. See <code>open_models.discovery_scope</code>.

The discovery cases were selected using earlier component measurements.
The two paraphrases use the same months and keep the final query tokens
fixed. The new-month tests use different months and frozen strengths. These
exercise separate forms of transfer.

[Paper](../paper/month-swaps.pdf) · [Reproduction commands](../REPRODUCE.md) · [Research context](related-work.md)
