# SequenceBench — Short Report

**Reproducible ML benchmarking for CRISPR guide-activity prediction**
Muhammad Haseeb Aslam · Human-Centered Approaches and Technologies · OvGU Magdeburg

> Read this one to understand the project start to finish. `REPORT.md` has the
> full method and the threats to validity; `README.md` documents the code.

---

## 1. The question

Standard benchmarking asks which model scores highest on a random split of the
data. This project asks something stricter:

> Which model performs best on sequence or experimental groups it has **never
> seen**, under conditions anyone can reproduce?

From which the central problem follows:

> **How do dataset overlap, evaluation splits and training-set size change the
> conclusions we draw about sequence prediction models?**

## 2. The task, in one picture

CRISPR edits a gene using a short **guide** — 30 letters of DNA — that tells the
enzyme where to cut. Some guides work well, others barely. Labs have measured
thousands of them, so for machine learning this is plain regression on strings:

```
sequence (30 letters)  ──►  model  ──►  activity rank (0 to 1)
```

The data is the public Doench set distributed with Microsoft Research's Azimuth:
**4,379 unique guides across 17 genes**, after collapsing duplicates.

What makes it more than a modelling exercise is who reads the output: a
researcher deciding which guide to spend a week of laboratory time on. An
overconfident model does not produce a slightly worse number in a table — it
sends a person to spend real resources on the wrong candidate. So the question
is not only *how accurate is this* but *how far should anyone trust it*.

---

## 3. What was done, phase by phase

Each phase is a runnable script; `python run.py` executes all of them plus the
test suite in about twelve minutes.

| Phase | What it does | What it found |
|---|---|---|
| **1** Data | Load, clean, audit. Deduplication exposed as a switch, not a hidden cleanup | 931 duplicate rows; one gene is a third of the data; verified every sequence belongs to exactly one gene |
| **2** Encoding + first model | One-hot encoding, ridge regression, one random split | ρ = 0.384. The model **independently rediscovered the PAM-proximal rule** — known CRISPR biology it was never told |
| **3** Splits | Random split vs holding out whole genes | Apparently no difference (+0.004). **This turned out to be wrong** — see phase 6 |
| **4** Three models | Ridge, gradient boosting, a small CNN | GBT best, CNN worst. Only the CNN dropped on every seed |
| **5** Learning curves | 120-cell grid: 3 models × 2 splits × 4 data sizes × 5 seeds | Ridge and GBT **cross over**: ridge wins with few labels, GBT with many |
| **6** Reference + calibration | Score Azimuth's frozen predictions as a control | Found the metric was **not comparable across splits**; corrected it; **reversed the phase 3 conclusion** |
| **7** Figures | The four figures below | — |
| **8** Dataset overlap | Raw (non-deduplicated) data through the same grid | Duplicates help high-capacity models far more: CNN +0.072, ridge +0.004 |

---

## 4. The findings, in four figures

### 4.1 Honest evaluation costs every model about 0.05

![What honest evaluation costs each model](results/figures/fig1_correction.png)

Holding out whole genes — testing on genes the model has never seen — costs
every model roughly 0.05 Spearman. The hollow markers show what the
uncorrected measurement reported; the bars show the truth after removing a
measurement artifact of +0.043.

Note how far the hollow marker for **ridge** is from its bar. Measured naively,
gene hold-out appeared to cost the linear model nothing at all. It actually
costs it **+0.047**, more than ten times the apparent figure.

The ordering matters too. The CNN loses about twice what ridge and GBT lose. A
model with more capacity has more room to exploit the leakage a random split
permits, so it has more to lose when that leakage is removed.

### 4.2 Why the correction was necessary

![The metric moves with sample size](results/figures/fig2_metric_artifact.png)

This is the project's most useful discovery, and it was an accident.

**The first result said nothing had happened.** Ridge scored 0.411 under the
random split and 0.407 under gene hold-out — a difference of +0.004, which is
ten times smaller than the seed noise. Read at face value: testing on genes the
model has never seen costs it nothing.

**The suspicion came from the reference.** Azimuth's predictions sit in the
dataset as a fixed column; it is never trained here, so there is no `fit` call
for it anywhere in the code. Scoring it meant running the same folds and reading
values out of that column. Yet it came out at **0.656 on the random split and
0.700 on the gene split**.

Nothing was learned between those two numbers. A predictor that cannot learn
cannot get better at anything — so a gap of +0.043 could not be skill, and could
not be leakage. It could only be the measuring instrument.

**The cause is sample size.** A random fold gives each gene about a fifth of its
rows; a gene fold gives a tested gene all of them. Per-gene Spearman shrinks on
smaller samples, so the gene split had been collecting free credit all along.

**Removing that credit changes the answer.** If the gene split was being handed
+0.043 it had not earned, then ridge's gene-split score of 0.407 is really:

```
gene score, as measured      0.407
free credit removed         -0.043
                            ──────
gene score, fairly measured  0.364

random split                 0.411
real gap                     0.411 - 0.364  =  +0.047
```

So the drop was never +0.004. It was **+0.047**, and it had been hidden because
the two splits were cheating by almost exactly the same amount in opposite
directions — the random split from leakage, the gene split from the metric. The
two cancelled, and the result read as zero.

The general fix follows from the observation: a predictor that **cannot learn**
is an ideal control, exactly like a calibration standard in a laboratory.
Anything that moves for it is measurement, not performance — so measure that
movement and correct for it.

### 4.3 Which model wins depends on how much data you have

![Learning curves, both splits](results/figures/fig3_learning_curves.png)

Ridge and gradient boosting **cross over**. Below roughly half the labels ridge
leads — at 25% it wins on all five seeds. Above it, GBT leads — at 100% it wins
on all five. The sign flips cleanly and unanimously at both ends, so this is a
real effect rather than an artifact of averaging.

So "which model is best" has no single answer on this dataset. It depends on
how many labels you have.

Note also that the left panel sits higher throughout. The random split does not
merely inflate the final score; it makes every model look **more data-efficient
than it is**.

### 4.4 What a researcher should take away

![Trust cards](results/figures/fig4_trust_cards.png)

The practical output is one card per model: the honest score, how much a random
split would have overstated it, and how much performance survives on less data.

On this dataset: **ridge** with a few hundred labels, **gradient boosting** with
thousands, and **not the CNN**, which trails at every size and is hurt most by
leakage.

---

## 5. The four research questions, answered

### RQ1 — How do simple sequence models compare with neural models?

**The simple models win outright here.** Gradient boosting leads at 0.440,
ridge follows at 0.407, and the CNN trails badly at 0.275 — it is last at every
training size and under both splits.

Two reasons. 4,379 rows is thin for a convolutional network. And as phase 2
showed, much of the available signal is linear and position-based: the strongest
single rule the data contains is "G at the PAM-proximal position helps", which a
120-weight linear model captures perfectly well.

The finding is not that neural networks are bad, but that capacity has to be
earned by the data — and here it is not.

### RQ2 — How much do rankings change between random and group-separated evaluation?

**The ranking does not change; the scores do.** GBT > ridge > CNN under both
splits. Changing the split did not change which model wins.

But every model's score falls by about 0.05, and by unequal amounts — so the
*gaps* between models change even though their order does not. A reader who
only compares rankings would conclude that the split does not matter; a reader
who quotes the absolute number would be overstating it, most of all for the
largest model.

And the ranking **is** unstable along a different axis — training-set size
(RQ3). So the honest answer is: the split was not what decided the winner here,
but it decided how much to believe the winner's number.

### RQ3 — Which approach performs best when training labels are limited?

**Ridge, up to roughly half the labels.** Then gradient boosting takes over.

Measured as the share of its own ceiling each model keeps:

| model | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| ridge | 71% | 89% | **96%** | 100% |
| gbt | 61% | 77% | 90% | 100% |
| cnn | 53% | 71% | 86% | 100% |

The ordering is monotonic in capacity. Ridge is at 96% of its ceiling with half
the labels, so collecting the rest buys it almost nothing — while GBT and the
CNN are still climbing, so for them more data is worth the laboratory cost.
That is a concrete, actionable answer for someone planning experiments.

### RQ4 — Are reported differences stable across seeds and preprocessing?

**No — and this is the question that most changed how the rest was measured.**
Four pieces of evidence:

**Seeds.** Running the identical configuration across five seeds gives a spread
of ±0.039. One run reporting 0.349 and another reporting 0.445 are the same
experiment. Any difference smaller than roughly twice that spread cannot be
distinguished from luck — which is why every number in this project carries
error bars and a count of how many seeds agreed on the sign.

**Preprocessing.** Simply choosing whether to deduplicate changes the CNN's
score by **+0.072** — larger than most of the differences between models. For
ridge the same choice is worth +0.004. A preprocessing decision nobody would
think to report is, for one model, the single biggest effect in the study.

**The measurement itself.** The metric was not comparable across the two
protocols being compared (§4.2). Before correction, the headline conclusion was
the opposite of the truth.

**Environments.** Ridge and gradient boosting reproduce exactly across machines.
The CNN moves by about ±0.01, because CPU threading changes the order of
floating-point accumulation. Worth knowing whenever a benchmark's conclusions
rest on a neural model.

And one failure of our own. Two machines produced different fold assignments
from identical code: `rng.shuffle()` was mutating a pandas index returned as a
view, severing gene names from their row counts. **Nothing raised an error.**
The results looked plausible and were wrong. It was caught only because two
people ran the same code on two machines — which is an argument for
reproducibility checks being part of a study rather than a courtesy to readers.
There is now a regression test for it.

---

## 6. What the project found, in five lines

1. **Honest evaluation costs about 0.05 Spearman**, for every model — and the
   naive comparison hides nearly all of it behind a metric artifact.
2. **Leakage advantage scales with model capacity.** Measured twice, by two
   independent routes: gene hold-out and duplicate rows.
3. **The best model depends on how much data you have**, not on the split.
4. **A benchmark that varies the evaluation procedure makes the metric an
   experimental variable** — and a predictor that cannot learn will measure it
   for free.
5. **A published score computed on a model's own training data is not a
   held-out result.** Azimuth leads our best honest model by +0.260, which is
   not skill — it is the value of marking your own homework.

## 7. Limitations

The dataset is small and unbalanced: 4,379 guides across 17 genes, one of which
is a fifth of the data. The calibrated drops cluster around 0.05 with seed
spreads of 0.025–0.053, so only the gradient-boosted result clears twice its
noise outright; ridge and the CNN rest additionally on sign consistency. The
calibration assumes the artifact is model-independent, having been measured on
one frozen predictor. And the comparison with Azimuth is not like-for-like,
because retraining it under our folds is impractical — its codebase is archived
and targets Python 2, which is itself a reproducibility finding.

**Scope.** This work evaluates computational prediction of recorded experimental
outcomes. It does not demonstrate that any predicted sequence is safe, effective
in patients, or suitable for clinical application.

---

*Reproduce everything with `python run.py`. Full method and threats to validity
in `REPORT.md`; code documentation and a concept guide in `README.md`.*
