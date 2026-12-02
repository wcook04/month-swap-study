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
- **Open-model Jacobian-lens examples.** The NNsight tutorial applies one
  France-to-China swap to language and capital prompts in Gemma 2 2B. The
  language changes to Chinese and Beijing rises in rank. The unedited capital
  prompt already misses Paris at rank one, which illustrates why the month
  replay checks clean success before counting a lost answer. [NNsight's published walkthrough](https://nnsight.net/tutorials/mini-papers/jacobian-lens/#3-swapping-concepts-in-lens-coordinates)
- **Calendar geometry.** Engels, Michaud, Liao, Gurnee and Tegmark used circular probes and interventions to test month arithmetic. Their work establishes a direct precedent for intervening on month representations. Here the plane comes from two fitted token directions, and success is judged on number and holiday prompts. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/d3221cdb27e49d9c1cd35ad254feccfe-Paper-Conference.pdf) · [Month intervention commands](https://github.com/JoshEngels/MultiDimensionalFeatures/tree/ff8c7eee8f13d78805f590ced6f3fc2227dd1daa)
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

## How to read the intervention figures

Gurnee et al. put a function prompt beside its completion in Figure 18, then compare top-token success across functions in Figure 19. Figure 1 of this paper gives the exact final query and the measured completion for each intervention arm. In RAVEL, the expected response depends on which attribute the prompt asks about. In the month task both queries should return the target month's answer. For October → April that means *four* and *Easter*. [Gurnee et al., flexible generalization](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) · [Huang et al., Figure 1](https://aclanthology.org/2024.acl-long.470.pdf#page=1)

Patchscopes identifies the position and layer of the intervention, the transformation, and the computation that follows it. Protocol 1 identifies those choices for our within-model edit. The arrows start at the state reached when the earlier edits have already acted. Each arrow adds a displacement of the same length within one prompt. Engels et al. measured calendar geometry in a learned representation. The angle diagram in Protocol 1 shows the three prescribed displacements on the holiday prompt. [Ghandeharioun et al., Figure 1](https://proceedings.mlr.press/v235/ghandeharioun24a.html) · [Engels et al., Section 5](https://proceedings.iclr.cc/paper_files/paper/2025/file/d3221cdb27e49d9c1cd35ad254feccfe-Paper-Conference.pdf#page=7)

The choice of an inner product affects the interpretation of directions. We use the Euclidean metric for a specific control, matching the length of the displacement within each prompt. Hernandez et al. tested affine approximations to relation decoding. Our four-angle fit asks the narrower question of how well one particular two-token score can be interpolated around a prescribed circle. Makelov et al. show why a successful subspace patch can leave the pathway used by the unedited model unresolved. [Park et al., ICML 2024](https://proceedings.mlr.press/v235/park24c.html) · [Hernandez et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/2b6d7285306fe896fca9b2e9a02ff6ec-Paper-Conference.pdf) · [Makelov et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf)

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

## Other findings from the experiment archive

These results share our interest in what a summary score hides. Their evidence
has different scopes, so they support separate analyses.

| Study | Result worth keeping | Evidence scope |
| --- | --- | --- |
| Cross-model factual swaps | The answer-gradient-orthogonal remainder kept 24 of the 59 successful replies in the 206-case CPU replay. The equal-length random control kept zero. | The gradient constraint is local to the clean state. It allows finite changes to affect the answer. [Parfenov’s pinned cases](https://github.com/P0rt/platos-key-small-models/tree/57933a007843be1be7a9745f22bd484b21ff262b) · [Tang’s motivation](https://www.lesswrong.com/posts/t5XkmebFK5jibQyek/the-j-lens-intermediate-swap-acts-partly-through-the-answer) |
| Circuit-Diff | Every one of 115 released doses with full primary recovery and KL at most one nat moved the other answer away from its clean target. | Reanalysis of the authors’ score-ablation release. [Included audit and exception](../case-studies/circuit-diff.md) |
| Workspace arithmetic | 37/185 expressions with a correct final-layer readout had a top-ranked product and answer somewhere in the released trace, but never a top-ranked first sum. The count was 7/185 at top ten. | Rank coverage at posted layer indices. [Figure 17](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-ooo-abcd) |
| Workspace dual-task probes | The two-concept “afterthought” condition had 29.95% simultaneous readouts against 40.51% under shuffling, a 10.56 percentage-point gap. | This condition is one of four in the authors’ [Figure 73 data](https://transformer-circuits.pub/2026/workspace/data/dual-task-simple/data.json). It measures co-occurrence of lens readouts. |
| Neuron steering | Selected neurons and trained vectors scored 143 and 144 successes out of 672, respectively. On the instruction to switch languages, the counts were 19/48 and 47/48. | The authors provide behavior totals. These bound the number of disagreeing prompt totals but do not identify the individual responses. [Figure 3 and protocol](https://alignment.anthropic.com/2026/neuron-basis-applications/#neuron-output-vectors-as-steering-vectors) |
| CHIVE | All three tools repeated 483 of the 720 errors made by the transcript-only baseline in the filtered sample. | The runs share the same predicting model. [CHIVE](https://alignment.anthropic.com/2026/chive/) |

The month-swap paper comes first because it combines a direct inference from
the authors’ data with new, paired intervention controls and a limited
transfer test. The other rows describe work from the broader research
archive. This repository packages the month runner, the [factual-swap audit](../case-studies/fact-control.md) and the [Circuit-Diff reanalysis](../case-studies/circuit-diff.md). The remaining rows link to the original researchers’ releases. Their readouts support our comparisons of rank coverage, co-occurrence, behavior totals and shared errors.

## Comparable research repositories

These releases informed how the evidence is presented here. The links point to the versions inspected.

| Public release | Convention used here |
| --- | --- |
| [Anthropic’s Jacobian lens](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/README.md) | The reader can go directly from the reference method to a worked intervention. Here the paper and the October → April case share the opening. |
| [Huang et al.’s RAVEL](https://github.com/explanare/ravel/blob/e421fc9e132b3613b1d0020f856d539217fb30ca/README.md) | Their data-format section says what each label tests. Our columns identify both prompts, their outputs and target ranks. |
| [Parfenov’s small-model replication](https://github.com/P0rt/platos-key-small-models/blob/57933a007843be1be7a9745f22bd484b21ff262b/README.md) | Results appear with denominators, filters and links to saved runs. Both companion analyses follow that convention. |
| [Meng et al.’s ROME](https://github.com/kmeng01/rome/blob/0874014cd9837e4365f3e6f3c71400ef11509e04/README.md) | A single-case demonstration and the full evaluation have separate entry points. Here readers can inspect a case before installing the CPU replay. |
| [Engels et al.’s calendar interventions](https://github.com/JoshEngels/MultiDimensionalFeatures/blob/ff8c7eee8f13d78805f590ced6f3fc2227dd1daa/README.md) | The README identifies which commands produce specific figures. Our evidence guide maps each paper table to its measurements. |
| [EleutherAI’s Pythia](https://github.com/EleutherAI/pythia/tree/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/case-studies) | A dedicated directory holds the paper’s case studies. Our two companion analyses each have a method, a worked result and a command in [case-studies/](../case-studies/). |
| [Tuned Lens](https://github.com/AlignmentResearch/tuned-lens/tree/abdac0c4de23d9f6d6c8459d576ad203aec15deb/docs) | Guides have a separate home from the package and tests. Our evidence guide and related-work notes live in [docs/](./). |
