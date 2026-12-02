# How this experiment emerged

Shone and Dunlap’s factual-recall traces prompted a question about internal edits. When the expected answer loses, what takes its place? In the month study, the final correction can make the model say the injected month name to a question about that month. We inspect the competing tokens and ask three questions of one edited month prefix. [Anthropic’s factual-recall study](https://alignment.anthropic.com/2026/neuron-basis-theory/) · [Evidence by claim](evidence.md)

## Primary sources for the weekday experiment

| What the paper draws on | Where to check it |
| --- | --- |
| Gurnee and colleagues at Anthropic applied a common Jacobian-lens swap across functions of the same argument in Claude. Our weekday runs edit one cue before a newly supplied chart. | [§3.4, Figs. 18–19 and Appendix A.13](https://arxiv.org/abs/2607.15495v1) · [Interactive results](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) · [Public month counts](../results/table-1-month-counts.csv) |
| Lindsey and colleagues intervened on the inferred state in a Dallas-to-capital prompt. Kamath and colleagues later changed the answer to a multiple-choice question by steering features on the key side of attention. | [Lindsey et al., “Swapping Alternative Features”](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) · [Kamath et al., “Multiple Choice”](https://transformer-circuits.pub/2025/attention-qk/index.html) |
| Gao and Gao change keys and values separately at demonstration-label tokens. Our intervention replaces both at the cue and tests one group of layers with the others held fixed. | [§3, Fig. 4 and Appendix D](https://arxiv.org/html/2611.05344v1#S3) |
| Li changes a previously processed field and compares refreshing only that field with recomputing subsequent positions. Our later chart is still absent when we construct the cache. | [§3, Fig. 3](https://arxiv.org/html/2606.17107v1#S3) |
| Loos and Eberle patch caches in both directions between base and fine-tuned models. Their gradual patch varies source ownership by token position. | [§§2.1 and 3.2](https://arxiv.org/html/2610.41480v1#S2.SS1) |
| Wu and Shomali transplant an operation's cache and vary operand name, line position and stored value. Our chart test separates the two old row numbers from the source and target weekday labels. | [Appendix E, Tables 7–8](https://arxiv.org/html/2609.24635v1#A5) |

## Row position and lexical retrieval

Gur-Arieh, Geva and Geiger distinguish positional, lexical and reflexive routes in bound-entity retrieval. This motivates moving weekday labels to different rows while keeping the assignment fixed. The two row-index predictions tested here are narrower than their mechanistic taxonomy. The separate cache experiment intervenes on a whole layer group at the cue and makes no head-specific claim. [Gur-Arieh et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2eeff35664016c7f0f8aa704f0d9a83e-Abstract-Conference.html) · [Order experiment](../scripts/row_order.py) · [Cache experiment](../scripts/cue_cache.py)

## Binding an entity to a supplied attribute

Feng and Steinhardt used causal interventions at entity and attribute positions to study how models bind values in context. RAVEL evaluates changes to an intended attribute alongside the preservation of other attributes. The weekday experiment here fixes the spelling of the cue, changes the preceding chart and appends a second chart to an already edited cache. It scores both the natural recipient answer and the donor-context alternative. [Feng and Steinhardt, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9d1b7fc578c0d2d6431fc26d736ecaf3-Abstract-Conference.html) · [Huang et al., ACL 2024](https://aclanthology.org/2024.acl-long.470/) · [Weekday protocol](../scripts/context_codes.py)

## What is being matched?

Gurnee et al. already compared verbal report after equal-magnitude interventions along components of a concept mean. Their sparse J-space decomposition used sixteen lens vectors, and their report metric was top-five inclusion. Our length control instead compares two rank-two projections of a specific month displacement at a lexical cue. Our naming-margin control also matches a measured output score while leaving the other branch outcomes free to differ. [Gurnee et al., §3.1, Fig. 8](https://transformer-circuits.pub/2026/workspace/) · [Our matching protocol](../scripts/prefix_matching.py)

Dumas et al. intervened on concept identity and output language in translation prompts. Opielka et al. compared the effect of function and concept vectors across input formats. Todd et al. transferred task operations across contexts. Our full names and abbreviations denote the same four entities and the questions are familiar from the demonstrations. The paired-prefix design tests whether edits that name the same month equally strongly give the same other outputs. [Dumas et al., ACL 2025](https://aclanthology.org/2025.acl-long.1536/) · [Opielka et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86b3697c4eb7792c951831636bfdacd5-Abstract-Conference.html) · [Todd et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ae163cb8788970e53b4fd9578141139-Abstract-Conference.html)

## What informed the paper

- **Concept and attribute swaps.** Gurnee et al. provide the Jacobian lens, the
  flexible-generalization protocol and the published Claude counts. Their
  procedure applies the same swap rule to separate function prompts. Their
  appendix studies changes in the target's rank even when it stays below
  first place. The month counts bound how often the same source–target pair
  gains one answer and loses another. RAVEL tests whether one attribute changes
  while other attributes stay fixed. Our month benchmark expects every answer
  to follow the target month. [Workspace study](https://arxiv.org/abs/2607.15495) · [RAVEL](https://aclanthology.org/2024.acl-long.470/) · [Feng and Steinhardt](https://arxiv.org/abs/2310.17191)
- **Open-model Jacobian-lens examples.** The NNsight tutorial applies one
  France-to-China swap to language and capital prompts in Gemma 2 2B. The
  language changes to Chinese and Beijing rises in rank. The unedited capital
  prompt already misses Paris at rank one, which illustrates why the month
  replay checks clean success before counting a lost answer. [NNsight's published walkthrough](https://nnsight.net/tutorials/mini-papers/jacobian-lens/#3-swapping-concepts-in-lens-coordinates)
- **Calendar geometry.** Engels, Michaud, Liao, Gurnee and Tegmark used circular probes and interventions to test month arithmetic. Their work establishes a direct precedent for intervening on month representations. Here the plane comes from two fitted token directions, and success is judged on number and holiday prompts. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/d3221cdb27e49d9c1cd35ad254feccfe-Paper-Conference.pdf) · [Month intervention commands](https://github.com/JoshEngels/MultiDimensionalFeatures/tree/ff8c7eee8f13d78805f590ced6f3fc2227dd1daa)
- **Geometry and controls.** Angular steering and angle–norm decomposition
  motivate measuring direction and size separately. Our paired readout tests
  rotate a fixed-length displacement. Tang separates an intermediate
  swap into the component along source and target answer-token directions and
  the orthogonal remainder. Our competitor control excludes the literal
  target-month token from the output ranking. It measures how often that token
  sits between the target answer and first place. A direct effect on answer
  scores can still be present. [Angular steering](https://arxiv.org/abs/2510.26243) · [Angle–norm decomposition](https://arxiv.org/abs/2606.06735) · [Answer-direction control](https://www.lesswrong.com/posts/t5XkmebFK5jibQyek/the-j-lens-intermediate-swap-acts-partly-through-the-answer)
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

## How an entity supplies attributes to a question

Geva et al. found that a subject's last token acquires information relevant to several attributes before the question-specific readout. Meng et al. localized causal contributions to factual recall at subject-token positions. Either observation makes a natural donor residual a useful positive control. Copying that residual could move several associations together. The new experiment compares two lexical cues for the same months and asks for the full name alongside three attributes. [Geva et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.751/) · [Meng et al., NeurIPS 2022](https://rome.baulab.info/) · [Four-question rows](../results/prefix-transfer.csv)

## How to read the intervention figures

Gurnee et al. put a function prompt beside its completion in Figure 18, then compare top-token success across functions in Figure 19. Figure 1 of the weekday paper follows the Thursday → Monday edit across a naming question and two color questions. In the separate October → April late-edit example the designated targets are *four* and *Easter*. The complete grid includes third outputs such as *Halloween* and *Cin*. [Gurnee et al., flexible generalization](https://transformer-circuits.pub/2026/workspace/index.html#fig-fig-flex-gen-summary) · [Full angle sweep](../results/table-2-october-april.csv)

Patchscopes identifies the intervention site, transformation and continuation. The late-edit supplement specifies those choices for the last correction. The paper fixes the edit at the last cue token before adding the question. Figure 2 shows exactly which cached entries differ in the paired lookup. [Ghandeharioun et al., Figure 1](https://proceedings.mlr.press/v235/ghandeharioun24a.html) · [Branch code](../scripts/shared_prefix.py)

Hernandez et al. tested affine approximations to relation decoding. Our gain test starts with a single observed token margin in the omitted state and uses four full-gain measurements to predict the half-gain curve for that margin. The earlier within-gain fits estimate other angles on the same curve. Makelov et al. show why a successful subspace patch can leave the pathway used by the unedited model unresolved. [Hernandez et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/2b6d7285306fe896fca9b2e9a02ff6ec-Paper-Conference.pdf) · [Makelov et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf) · [Gain prediction rows](../results/gain-predictions.csv)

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
the authors’ data with paired intervention controls, a saved-logit analysis
and a shared-prefix experiment. The other rows describe work from the broader research
archive. This repository packages the month runner, the [factual-swap audit](../case-studies/fact-control.md) and the [Circuit-Diff reanalysis](../case-studies/circuit-diff.md). The remaining rows link to the original researchers’ releases. Their readouts support our comparisons of rank coverage, co-occurrence, behavior totals and shared errors.

## Comparable research repositories

These releases informed how the evidence is presented here. The links point to the versions inspected.

| Public release | Convention used here |
| --- | --- |
| [Anthropic’s Jacobian lens](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/README.md) | The reader can go directly from the reference method to a worked intervention. Here the paper and README open with a worked Thursday → Monday prefix experiment. |
| [Huang et al.’s RAVEL](https://github.com/explanare/ravel/blob/e421fc9e132b3613b1d0020f856d539217fb30ca/README.md) | Their data-format section says what each label tests. Our columns identify both prompts, their outputs and target ranks. |
| [Parfenov’s small-model replication](https://github.com/P0rt/platos-key-small-models/blob/57933a007843be1be7a9745f22bd484b21ff262b/README.md) | Results appear with denominators, filters and links to saved runs. Both companion analyses follow that convention. |
| [Meng et al.’s ROME](https://github.com/kmeng01/rome/blob/0874014cd9837e4365f3e6f3c71400ef11509e04/README.md) | A single-case demonstration and the full evaluation have separate entry points. Here readers can inspect a case before installing the CPU replay. |
| [Engels et al.’s calendar interventions](https://github.com/JoshEngels/MultiDimensionalFeatures/blob/ff8c7eee8f13d78805f590ced6f3fc2227dd1daa/README.md) | The README identifies which commands produce specific figures. Our evidence guide maps each paper table to its measurements. |
| [EleutherAI’s Pythia](https://github.com/EleutherAI/pythia/tree/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/case-studies) | A dedicated directory holds the paper’s case studies. Our two companion analyses each have a method, a worked result and a command in [case-studies/](../case-studies/). |
| [Tuned Lens](https://github.com/AlignmentResearch/tuned-lens/tree/abdac0c4de23d9f6d6c8459d576ad203aec15deb/docs) | Guides have a separate home from the package and tests. Our evidence guide and related-work notes live in [docs/](./). |
