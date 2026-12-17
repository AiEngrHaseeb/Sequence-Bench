# SequenceBench — Short Report

**Reproducible ML benchmarking for CRISPR guide-activity prediction**
Muhammad Haseeb Aslam · Human-Centered Approaches and Technologies · OvGU Magdeburg

---

## The question

Standard benchmarking asks which model scores highest on a random split of the
data. This project asks a stricter question: which model performs best on
sequence or experimental groups it has **never seen**, under conditions anyone
can reproduce? Put formally, the problem is how dataset overlap, evaluation
split and training-set size change the conclusions we draw about sequence
prediction models.

The testbed is CRISPR guide-activity prediction, taken from the public Doench
dataset distributed with Microsoft Research's Azimuth. A guide is 30 letters of
DNA; its activity is a rank between 0 and 1. The task is plain regression on
strings. What makes it worth studying is who reads the output: a researcher
choosing which guide to spend a week of lab time on.

## What was done

Three models of increasing capacity — ridge regression, gradient-boosted trees
and a small 1-D CNN — were trained on identical one-hot inputs and evaluated two
ways: a conventional random split, and a group split holding out whole genes.
Both were run at four training-set sizes and five random seeds, giving 120 grid
cells. The primary metric is Spearman correlation computed **within each gene**,
because the decision the model supports is a ranking one.

## Five findings

**1. Honest evaluation costs every model about 0.05 Spearman — and the naive
comparison hides almost all of it.** Measured directly, holding out whole genes
appeared to cost ridge nothing (+0.004). After correcting a flaw in the metric
(finding 2), the real figure is **+0.047**. Every model loses roughly this much;
the CNN loses about twice as much, consistent with higher-capacity models having
more room to exploit the leakage a random split permits.

**2. The metric itself was not comparable across the two splits, and a frozen
predictor exposed it.** Azimuth's stored predictions are a fixed column — it is
never trained here — yet it scored 0.700 on the gene split against 0.656 on the
random one. Identical predictions, identical data. Since nothing was learned,
that **+0.043 gap can only be measurement**. The cause is sample size: a random
fold gives each gene about a fifth of its rows, and per-gene Spearman shrinks on
smaller samples. Because a predictor that cannot learn makes an ideal control,
that offset was measured and subtracted from every model comparison.

**3. Duplicate rows are a second leakage channel, ordered the same way.**
Running the raw data, where 27.5% of test rows repeat a training sequence, the
linear model gains +0.004 while the CNN gains +0.072 — on every seed. Together
with finding 1 this gives two independent measurements of the same mechanism:
what leakage buys a model depends on its capacity to memorise. Grouping by gene
closes both channels, since every copy of a sequence belongs to the same gene.

**4. Which model wins depends on how many labels you have, not on the split.**
Ridge and gradient boosting cross over: ridge leads below roughly half the
labels (5/5 seeds at 25%), gradient boosting above it (5/5 seeds at 100%). The
ranking was identical under both splits, so here the split does not decide the
winner — the amount of data does.

**5. A score computed on a model's own training data is not a held-out result.**
Azimuth leads our best honest model by +0.260. That gap is not evidence of a
better model; it is the size of the advantage that scoring in-sample confers,
and it dwarfs every effect measured in this study.

## What it means for someone using these models

The deliverable for a researcher is a **trust card** per model: the honest
score, how much a random split would have overstated it, and how much
performance survives on less data. On this dataset that reads as: use ridge
with a few hundred labels, gradient boosting with thousands, and not the CNN,
which trails at every size and is hurt most by leakage.

The wider point is that a benchmark number is not self-explanatory. The same
models on the same data told two different stories depending on how they were
tested and how the result was measured.

## Limitations

The dataset is small (4,379 unique guides across 17 genes), and one gene
accounts for a fifth of it. Azimuth could not be retrained under our folds for a
like-for-like comparison, since its codebase is archived and targets Python 2 —
itself a reproducibility finding. Effect sizes for the CNN remain inside the
seed noise, so its larger drop is suggestive rather than established, even
though it held on 5 seeds out of 5. The significance threshold used throughout
(twice the measured noise) is a convention, stated rather than derived.

Scope: this work evaluates computational prediction of recorded experimental
outcomes. It makes no claim that any predicted sequence is safe or effective in
a clinical setting.

---

*Full method, results and reproduction instructions: `REPORT.md` and `README.md`.
Figures: `results/figures/`. Every number traces to the complete run logged in
the README appendix.*
