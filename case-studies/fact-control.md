# Factual swaps beyond the clean answer gradients

**Companion analysis.** Sergei Parfenov released small-model factual swaps
that use the cross-model alignment method of Cheng et al. The cases are drawn
from Meng et al.’s CounterFact data. We used the 206 directed Qwen2.5-0.5B to
SmolLM2-360M evaluation cases to ask which successful swaps survive after
removing the part of the edit along the clean answer gradients. Angela Tang’s
Jacobian-lens analysis motivates the answer-direction comparison.
[Pinned Parfenov results](https://github.com/P0rt/platos-key-small-models/blob/57933a007843be1be7a9745f22bd484b21ff262b/results/qwen05_to_smol360.json) · [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [CounterFact](https://rome.baulab.info/) · [Tang’s analysis](https://www.lesswrong.com/posts/t5XkmebFK5jibQyek/the-j-lens-intermediate-swap-acts-partly-through-the-answer)

Parfenov’s published rotation produced the donor answer on 66/206 swaps.
Our fitted rotation produced it on 59/206. The two runs agreed on 57 hits
and 138 misses. Nine swaps succeeded only in the original and two only in our
replay. The controls below use the 59 successes from our own full edit as
their baseline. The cause of the eleven label differences is unresolved.
[Original results](../data/parfenov-qwen05-to-smol360.json) · [Cases side by side](../results/fact-cases.csv)

## Intervention

At the clean recipient subject token, we differentiate the log probabilities
of the first donor-answer token and the first original-answer token with
respect to the layer-16 activation. Each swap begins with the same clean
activation and its recorded fitted key. We split the key displacement into
its projection onto the two-gradient span and the perpendicular remainder,
then rerun the two components independently on CPU. The random control
uses the same perpendicular space and has the same displacement length
as the remainder.

The saved float32 vectors let us verify both controls directly. Across all 206
rows, the largest relative error in adding the components back to the full
displacement is **4.9 × 10⁻⁸**. The largest relative length difference
between the remainder and random control is **1.0 × 10⁻⁸**. Recomputed
inner products for the remainder have absolute first-order log-probability
changes below **1.2 × 10⁻⁷** at the clean activation.

## Outcomes

| Intervention | Donor answers out of 206 | Retained out of 59 full-swap successes |
| --- | ---: | ---: |
| Full fitted swap | 59 | 59 |
| Answer-gradient projection | 15 | 13 |
| Perpendicular remainder | 24 | 24 |
| Equal-length random perpendicular control | 0 | 0 |

Among the 59 full-swap successes, both components succeed separately in **4**,
only the projection in **9**, only the remainder in **20**, and neither in
**26**. In five of the 24 remainder successes, the donor's first token is
more probable under the remainder than under the full edit. Case 76 is an
example. The donor token Russian has probability **0.0103%** with the clean
activation, **15.4%** with the full edit, and **60.0%** with the remainder.
The remainder changes the answer from **Dutch** to **Russian**. The gradient
constraint holds at the clean activation. A finite edit can still change
the model’s downstream computations and answer rankings.

This companion uses a subject-token swap between independently trained
models. The [month study](../paper/month-swaps.pdf) changes the last edited block of a
within-model swap. Its experiments leave the corresponding answer-gradient
test open.

## Recheck the archive

Open the [case table](../results/fact-cases.csv) and search for
`qwen05_to_smol360:76` to see the first token and the full-answer hit flag
under each of the four interventions. The [column guide](../results/README.md#factual-swaps)
shows how to recover the 24/59 comparison in a spreadsheet.

```sh
month-swap fact-control
month-swap fact-control --case qwen05_to_smol360:76
```

The command verifies the two packaged checksums, reconstructs each
decomposition and its first-order predictions, then counts full-answer hits
from the archived outcome flags. The [case data](../data/fact-control.json)
links each row to Parfenov’s case ID and CounterFact fact IDs. The
[vector file](../data/fact-control.f32.gz) contains the measured clean and
injected activations and both gradients, with the field order recorded in the
case data. The audit uses saved measurements. New model forwards are outside
this command.
