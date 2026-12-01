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

## Results in order

| Question | Best case or result | Where to check it |
| --- | --- | --- |
| Does doubling strength improve all functions together? | Anthropic’s month counts force 4–6 directions that gained the number and lost the holiday. | [Published counts](data/published-counts.json) and [Figure 19](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary). The figure gives totals at double strength. |
| Where can the holiday change? | SmolLM2 July → February at strength 3 gives **two / Valentine** through block 27 and **two / February** including block 28. | <code>month-swap case july-to-february --model smol360</code>, under the dose curves. |
| Does the length of the edit account for the loss? | In the selected fitted failures, 8/14 in-plane and 3/28 off-plane rotations of the same size kept the number and lost the holiday. Off-plane rotations kept the number in 27/28. | <code>same_size_controls</code> in the JSON report. Counts reuse settings across directions. |
| Can direction restore the holiday? | On the selected discovery panel, 7/7 fitted losses had a recovery angle. Qwen October → April is the clearest angle sweep. | <code>month-swap case october-to-april</code> returns the discovery and rewording panels. |
| Does an angle carry to altered wording? | The angle fixed on the original wording repairs 4/5 reproduced failures on each paraphrase. Mirrored angles repair 0/5 and 1/5. | <code>open_models.wordings</code> in the report and <code>month-swap reproduce</code> for a fresh CPU check. |
| What happens when we add another function? | SmolLM2 February → July at late strength 2 → 1.25 keeps **seven**, recovers **Independence**, and loses **summer** to **winter**. Both settings score 2/4. | <code>four_function_witness</code> in the report and <code>month-swap case february-to-july --model smol360</code>. |
| Does the same setting carry to new months? | July → February showed the same fixed-contrast split in both models. Across the additional months, two directions passed the unedited checks in both models and neither showed a shared split at the preselected settings. | <code>month-swap case december-to-november</code> shows the full strength grids and final-block tests. |

The discovery cases were selected using earlier component measurements.
The two paraphrases use the same months and keep the final query tokens
fixed. The new-month tests use different months and frozen strengths. These
exercise separate forms of transfer.

[Paper](paper/month-swaps.pdf) · [Reproduction commands](REPRODUCE.md) · [Research context](RESEARCH-NOTES.md)
