# How this experiment emerged

The research began with a question about errors after an intervention: when a model
loses the intended answer, why does it pick that particular replacement? Shone and
Dunlap’s factual-recall traces motivated the question. The month experiment makes
it concrete by holding the month number correct while measuring which holiday
answer wins. [Anthropic’s factual-recall study](https://alignment.anthropic.com/2026/neuron-basis-theory/)

## What informed the paper

- **Concept and attribute swaps.** Gurnee et al. provide the Jacobian lens, the
  flexible-generalization protocol and the published Claude counts. We pair their
  function counts by implication and run separate within-model controls on small
  checkpoints. Appendix A.13 suggests that a weak edit can move the correct
  answer upward without bringing it to rank one. The month counts establish
  a limit to interpreting a stronger edit as progress on all functions.
  RAVEL's Cause and Iso metrics separate changing a chosen attribute from
  preserving other attributes. Here both answers should move to the new month. [Workspace study](https://arxiv.org/abs/2607.15495) · [RAVEL](https://aclanthology.org/2024.acl-long.470/) · [Feng and Steinhardt](https://arxiv.org/abs/2310.17191)
- **Geometry and controls.** Angular steering and angle–norm decomposition
  motivate measuring direction and size separately. Our paired readout tests
  rotate a fixed-length displacement. Tang’s J-lens control points to the
  possibility that a patch acts through directions associated with the answer
  itself. The month runs leave that explanation available. [Angular steering](https://arxiv.org/abs/2510.26243) · [Angle–norm decomposition](https://arxiv.org/abs/2606.06735) · [Answer-direction control](https://www.lesswrong.com/posts/t5XkmebFK5jibQyek/the-j-lens-intermediate-swap-acts-partly-through-the-answer)
- **Cross-model work.** Cheng et al.’s Plato’s Key maps a donor activation
  between model coordinate systems. Parfenov released a small-model replication.
  Our separate audit replayed all 206 held-out swaps and compared fitted and
  unconstrained directions. These runs raised the question of whether matching
  an intended answer hides changes in other outputs. The month study estimates
  directions independently within each checkpoint. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Pinned Parfenov replication](https://github.com/P0rt/platos-key-small-models/tree/57933a007843be1be7a9745f22bd484b21ff262b)
- **Factual-edit controls.** Our audit of released Circuit-Diff dose curves
  found that recovering the primary readout could coincide with worse recovery
  of the other answer. That helped motivate publishing both readouts and the
  exact wrong output in this study. Our audit of Thomas’s MedGemma release
  similarly found cases where ROUGE-L and clinical entity F1 moved in opposite
  directions. These are different interventions and evaluation tasks.
  [Circuit-Diff](https://arxiv.org/abs/2609.23892v1) · [Thomas’s release](https://github.com/johnyquest7/plato_new/tree/2e4533c84ebdbac264563f863bfa284bb3e700ac)

## What stayed outside this paper

The earlier Qwen campaign tested neuron transplants, recurrent decay and
reasoning-loop edits. It verified some intervention mechanics. The large-model
revision edit repaired zero of four baseline misses in a forced-choice evaluation.
Every output in the smaller four-arm pilot hit its generation cap, and the
longer retry preserved zero completed draws. Those runs answer different
questions, with incomplete behavioral evidence. The month experiment
gave us correct unedited checks, two scored outputs per direction and completed
CPU runs.

The broader archive also contains audits of Anthropic’s arithmetic and
dual-task figures, neuron ablation traces and CHIVE prediction errors. They
remain independent observations. This release includes the month evidence
needed to inspect the figures and rerun the claimed comparisons.

The complete month archive keeps several negative results that constrain the
paper. In particular, the exact two-strength contrast that worked on a
February-target example failed to transfer to the eligible additional-month
directions. The two models also lost different readouts on a second
preselected contrast. Rewording transfer of an angle uses the original four
months, so it cannot settle transfer to new concepts.
