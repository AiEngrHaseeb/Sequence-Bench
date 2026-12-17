# SequenceBench — Full Report

**Reproducible ML benchmarking for CRISPR guide-activity prediction**

Muhammad Haseeb Aslam
Human-Centered Approaches and Technologies · Otto-von-Guericke University Magdeburg

---

## Abstract

Machine-learning benchmarks are usually settled on a random split of the
available data. This project asks whether the conclusions such benchmarks
produce survive a stricter evaluation, using CRISPR guide-activity prediction as
the testbed. Three models of increasing capacity were compared across two split
strategies, four training-set sizes and five random seeds.

The headline result is that holding out whole genes costs every model roughly
0.05 Spearman, and that a conventional comparison hides nearly all of that loss.
The reason it hides it turned out to be the study's most useful finding: the
evaluation metric was itself not comparable across the two protocols being
compared. A predictor that cannot learn — Azimuth's stored predictions —
revealed and then quantified the distortion, allowing it to be corrected. Before
that correction, a linear baseline appeared entirely unaffected by gene
hold-out; afterwards its loss is more than ten times larger.

A second result concerns which model to pick. The ranking was stable across both
splits, but not across training-set size: a linear model leads below roughly
half the labels and gradient boosting above it. "Which model is best" therefore
has no single answer on this dataset.

---

## 1. Introduction

### 1.1 The research problem

Standard benchmarking asks:

> Which model performs best on a random split?

SequenceBench asks:

> Which model performs best on unseen sequence or experimental groups, under
> reproducible conditions?

From which the central problem follows:

> **How do dataset overlap, evaluation splits and training data size affect
> conclusions about sequence prediction models?**

### 1.2 Why this matters beyond the leaderboard

Biological sequences can be written as strings and fed to a model that predicts
a measured quantity. The familiar failure mode is that a model appears to
perform well because similar sequences, or samples from the same experimental
group, appear on both sides of the split. The score is then partly a measure of
recall rather than of generalisation.

What makes this a human-centered problem rather than only a technical one is the
decision the number supports. A researcher reads a predicted activity and
chooses which guide to test next; a laboratory experiment costs weeks and
money. An overconfident model does not produce a slightly worse figure in a
table — it sends a person to spend real resources on the wrong candidate. The
question is therefore not only *how accurate is this model* but *how far should
anyone trust this number*.

### 1.3 Research questions

| | Question |
|---|---|
| **RQ1** | How do simple sequence models compare with neural models? |
| **RQ2** | How much do model rankings change between random and group-separated evaluation? |
| **RQ3** | Which approach performs best when training labels are limited? |
| **RQ4** | Are reported differences stable across random seeds and reasonable preprocessing choices? |

---

## 2. Data

### 2.1 Source

Guide-activity measurements from Doench et al., as distributed with Microsoft
Research's [Azimuth](https://github.com/MicrosoftResearch/Azimuth) repository
(`azimuth/data/FC_plus_RES_withPredictions.csv`, BSD-3-Clause). Each row pairs a
30-nucleotide sequence with a measured activity, the gene targeted, and the drug
screen in which it was measured.

### 2.2 Structure of a record

The 30-mer is not an arbitrary window. Positions 25 and 26 are `G` in every row,
which identifies the **PAM site** (NGG) — the motif that tells the CRISPR enzyme
where to cut. The layout is therefore:

```
[0-3]      [4 ─────── 23]      [24-26]    [27-29]
4nt        20nt guide          N G G      3nt
context                        PAM
```

This becomes relevant in §4.1, where the linear baseline independently
rediscovers it.

### 2.3 Target variable

The target is `score_drug_gene_rank`, an activity **rank between 0 and 1
computed within each gene and screen**. Raw activity is measured on different
scales for different genes, so raw values are not comparable across genes; the
rank places every gene on one scale. It also matches the decision the model
supports — not "what is the exact value" but "which guide should I test first".

Azimuth's own `predictions` column was excluded from the feature set from the
outset, since Azimuth was fitted on this same data and using its output as input
would hand a model the answer. The exclusion is structural rather than
conventional: the encoder reads only the `sequence` column, so the reference
cannot reach a model by accident. It is retained for the role it plays in §5.

### 2.4 Audit

| | deduplicated | raw |
|---|---|---|
| rows | 4,379 | 5,310 |
| unique sequences | 4,379 | 4,379 |
| duplicate rows | 0 | **931** |
| genes | 17 | 17 |
| largest gene share | 21.1% | **34.8%** (MED12) |
| sequences spanning >1 gene | 0 | 0 |

Two properties shape everything that follows. First, 931 rows are repeats of a
sequence measured in more than one drug screen, so a random split can place
identical sequences on both sides. Second, the data is severely unbalanced: one
gene, MED12, accounts for roughly a third of the raw rows.

The final row records a verification rather than an observation. The entire
group-split argument rests on the assumption that a sequence belongs to exactly
one gene; were that false, grouping by gene would not remove the overlap. The
loader checks it and refuses to proceed if violated.

### 2.5 Deduplication as an experimental variable

Duplicates are collapsed into one row whose activity is the mean of its
measurements — but deduplication is exposed as a switch, not applied as a hidden
cleanup step. Since the research problem names dataset overlap as a factor, it
has to be something the experiment controls rather than something the data
preparation removes. Measured:

```
deduplicated + random split  →  rho 0.411,  train/test sequence overlap  0.0%
raw          + random split  →  rho 0.415,  train/test sequence overlap 27.5%
```

Exact-duplicate leakage therefore inflates the score by about 0.004 for the
linear baseline — small, and as §5 shows, smaller than the distortion
introduced by the metric itself.

---

## 3. Method

### 3.1 Encoding

Each sequence is one-hot encoded into a `(4, 30)` matrix. The alternative of
mapping `A=1, C=2, G=3, T=4` is rejected because it asserts an ordering and a
distance between the four bases that does not exist. Unknown characters become
an all-zero column rather than a guessed base.

The encoding is produced once and shared by every model — flattened to 120
features for ridge and the trees, kept as four channels for the CNN. If models
saw different features, a difference in their scores would no longer be a
statement about the models.

### 3.2 Models

A deliberate ladder of capacity, since capacity is the variable of interest:

| model | what it can represent | room to memorise a gene |
|---|---|---|
| `ridge` | 120 position-level weights, no interactions | none |
| `gbt` | combinations of positions; Azimuth's own model family | some |
| `cnn` | motifs and non-linear structure | most |

All three expose `fit`/`predict`, so the experiment runner is agnostic to which
is being trained. The gradient-boosted model is a modern reimplementation in
Azimuth's spirit, not the original artifact, which is archived and targets
Python 2.

### 3.3 Splits

**Random split** — shuffle rows, cut 80/20, one split per seed. This is the
control condition and also ordinary practice; making it more sophisticated would
mean changing the very thing being compared against.

**Gene split** — whole genes held out, five folds per seed. With 17 genes,
holding out three or four once would leave the remainder untested, so every gene
takes a turn.

Balancing the gene folds requires care, since MED12 alone is a fifth of the
data. Sorting genes by size and packing greedily produces balanced folds but
makes the seed irrelevant, since the sort erases the shuffle. Shuffling without
sorting restores seed-dependence but produces badly uneven folds. The resolution
is **randomised restarts**: generate 200 random orders from the seed, pack each,
keep the most balanced. Fold sizes then land between 819 and 924 against an
ideal of ~875, and each seed yields a genuinely different partition.

Train/test sequence overlap is measured and recorded for every run, so leakage
is a column in the results table rather than a claim in the discussion.

### 3.4 Metric

Spearman correlation, computed **within each gene** and averaged. Spearman
rather than MSE because the supported decision is a ranking one: a model whose
predictions are all half the true value but correctly ordered is perfect for the
researcher, and MSE would penalise it. Per-gene rather than pooled because a
pooled correlation over a multi-gene fold partly rewards a model for
distinguishing *genes* rather than ranking guides *within* one. Azimuth reported
Spearman as well, keeping the numbers comparable.

Genes contributing fewer than ten rows to a fold are skipped as too small to
estimate. This choice interacts with §5.

### 3.5 Protocol

```
3 models × 2 splits × 4 training fractions × 5 seeds = 120 cells
```

Training fractions are 10%, 25%, 50% and 100%. **Only the training set is
reduced; the test fold is never subsampled** — otherwise a drop at 10% could
reflect either less training data or a different test set, and the two causes
could not be separated.

The seed controls fold assignment, which rows survive the training fraction, and
CNN weight initialisation. It governs fold assignment deliberately: fixing the
folds and varying only initialisation would measure the wrong variance, since a
second team re-running a study does not inherit the first team's arbitrary fold
assignment.

For the gene split the five folds are averaged within a seed before anything
else, so each seed contributes one number and both splits end with five numbers
— which is what makes the comparison fair.

Comparisons between conditions that ran on the same seeds are **paired**: the
difference is computed per seed and then averaged. Comparing two means against
their separate spreads discards that pairing and inflates both, hiding real
signal. Alongside the magnitude, the number of seeds on which the difference
kept its sign is reported; under no real effect, five out of five landing on the
same side has roughly a 3% chance.

---

## 4. Results

All figures referenced below are in `results/figures/`. Every number traces to
the complete run logged in the README appendix, produced from an empty results
directory.

### 4.1 The linear baseline recovers known biology

Ridge on a single random split reaches ρ = 0.384, against −0.048 for a random
guess. That control matters: had the random guess also scored highly, it would
indicate a bug in the scoring code rather than a competent model.

More interesting is what the model learned. Its three strongest weights are:

```
position 23 with G  →  activity increases  (+0.093)
position 23 with T  →  activity decreases  (-0.060)
position 23 with C  →  activity decreases  (-0.050)
```

Position 23 is the last nucleotide of the 20-mer guide, directly adjacent to the
PAM (§2.2). That the PAM-proximal base matters most, with G favourable and C/T
unfavourable, is an established finding in the CRISPR literature. It was never
supplied to the model.

This serves two purposes: a sanity check that the pipeline is learning real
structure rather than noise, and a first indication of *what kind* of structure
exists in this data — position-level rules that hold across genes, rather than
gene-specific patterns. §4.3 returns to this.

### 4.2 Raw comparison of the two splits

```
split      rho (mean ± sd)
random     0.411 ± 0.039
gene       0.407 ± 0.013
raw drop   +0.004
```

Taken at face value this says gene hold-out costs a linear model nothing. **That
reading is wrong**, for reasons established in §5. What survives from this
comparison unchanged is the variance structure. Fold by fold (seed 2):

```
fold 0: MED12 alone             →  rho 0.383
fold 1: NF1, TADA1              →  rho 0.287   ← worst, under every seed
fold 2: CD43, CD45, CUL3...     →  rho 0.470
fold 3: CCDC101, CD13, CD28...  →  rho 0.411
fold 4: CD15, CD33, CD5...      →  rho 0.415
```

Some genes are simply harder. For a researcher this is the operative finding:
average performance is adequate, but on a particular new gene the model may be
little more than half as good. The random split conceals this entirely, because
every one of its folds contains all 17 genes.

### 4.3 Three models and the capacity hypothesis — RQ1

§4.1 suggested why a linear model might be indifferent to gene hold-out: it can
only represent position-level rules, which transfer to any gene, so there is
nothing gene-specific for it to lose. That predicts higher-capacity models
should fall further.

![What honest evaluation costs each model](results/figures/fig1_correction.png)

```
model     random          gene           raw drop (paired)   signs
ridge     0.411 ±0.039    0.407 ±0.013    +0.004 ±0.039      3/5
gbt       0.447 ±0.032    0.440 ±0.011    +0.007 ±0.032      3/5
cnn       0.324 ±0.047    0.275 ±0.007    +0.050 ±0.050      5/5
```

The prediction holds directionally. Only the CNN drops on every seed; ridge and
gradient boosting flip sign across seeds, which is the signature of no effect.

Gradient boosting is the strongest model under both splits — notable, since
gradient boosting is also what Azimuth settled on, suggesting that choice suited
this data. The CNN trails badly: 4,379 rows is thin for a convolutional network,
and as §4.1 indicated, much of the available signal is linear and
position-based.

### 4.4 Learning curves and a crossover — RQ3

![Learning curves on both splits](results/figures/fig3_learning_curves.png)

Scores on the honest split across training-set size:

```
            10%      25%      50%     100%
ridge     0.288    0.361    0.390    0.407
gbt       0.270    0.339    0.394    0.440
cnn       0.145    0.195    0.235    0.275
```

Ridge and gradient boosting cross. Paired per-seed comparison:

| fraction | ridge | gbt | paired difference | seeds won |
|---|---|---|---|---|
| 0.10 | 0.288 | 0.270 | +0.018 | 4/5 ridge |
| 0.25 | 0.361 | 0.339 | +0.022 | **5/5 ridge** |
| 0.50 | 0.390 | 0.394 | −0.003 | 1/5 ridge |
| 1.00 | 0.407 | 0.440 | −0.033 | **0/5 ridge** |

The sign flips cleanly and unanimously at both ends, so the crossover is real
rather than an artifact of averaging.

**This is a second answer to RQ2 on a different axis.** §4.3 found the ranking
stable across splits; it is not stable across training-set size. On this dataset
"which model is best" has no single answer — it depends on how many labels are
available, which is precisely what the central problem predicted about training
data size.

Data efficiency, as a share of each model's own ceiling:

```
model    split     10%    25%    50%   100%
ridge    gene      71%    89%    96%   100%
gbt      gene      61%    77%    90%   100%
cnn      gene      53%    71%    86%   100%
```

The ordering is monotonic in capacity. Ridge reaches 96% of its ceiling with half
the labels, so further collection buys it almost nothing; gradient boosting and
the CNN are still climbing, so for them more data is worth acquiring.

Comparing a model's two rows also shows the random split makes every model look
**more data-efficient than it is** — ridge keeps 78% at 10% of labels under the
random split against 71% under the honest one.

### 4.5 Dataset overlap — the third factor

The central problem names three factors. Splits and training-set size became
grid axes in §3.3 and §3.5; overlap became one by running the raw,
non-deduplicated data through the same machinery, where 27.5% of test rows have
their exact sequence in training.

```
model    deduped          raw             gain (paired)    signs
ridge    0.411 ±0.039     0.415 ±0.033     +0.004 ±0.036    3/5
gbt      0.447 ±0.032     0.470 ±0.037     +0.023 ±0.056    3/5
cnn      0.324 ±0.047     0.396 ±0.035     +0.072 ±0.037    5/5
```

What a model gains from being allowed to meet the same sequence on both sides
rises steeply with capacity. Ridge takes almost nothing from it, which is
consistent with §4.1: a model holding 120 position-level weights has no
mechanism for recognising a specific sequence it has already seen. The CNN
takes +0.072, on every seed.

Set beside the gene hold-out figures from §5.3, the two leakage channels agree:

| model | gains from duplicates | loses to gene hold-out |
|---|---|---|
| ridge | +0.004 | +0.047 |
| gbt | +0.023 | +0.051 |
| cnn | +0.072 | +0.093 |

Both columns are monotonic in capacity. This is a third independent line of
evidence for the same mechanism, and the first that does not depend on the
calibration of §5 — duplicates are measured within one split, so the metric
artifact does not enter.

Grouping by gene closes both channels at once: every copy of a sequence belongs
to the same gene, so a gene split can never separate a duplicate pair.

---

## 5. The metric artifact, and correcting for it

This section describes the study's methodological contribution. It was
discovered by accident and it changed an earlier conclusion.

### 5.1 The observation

Azimuth's predictions are a fixed column; nothing is trained. Scored on the same
test folds our models were scored on:

```
azimuth  random split : 0.656 ± 0.014
azimuth  gene   split : 0.700 ± 0.006
offset               : +0.043 ± 0.013
```

Identical predictions, identical data, different number. Since nothing was
learned, **that gap cannot be leakage or skill — it can only be the metric.**

![The metric moves with sample size](results/figures/fig2_metric_artifact.png)

### 5.2 The mechanism

The quantity that differs between the two protocols is how many rows of each
gene reach a test fold. Under the gene split a tested gene contributes all of
its rows; under the random split it contributes about a fifth of them. Measuring
the frozen predictor while varying only that quantity:

| rows per gene | mean per-gene ρ |
|---|---|
| ~257 (all) | 0.689 |
| ~128 | 0.682 |
| ~50 | 0.674 |
| ~25 | 0.658 |

Per-gene Spearman shrinks on smaller samples, so the random split is measured
with a systematic handicap. A second contribution comes from weighting: the gene
split gives each **fold** equal weight regardless of how many genes it holds, so
a single-gene MED12 fold carries a full fifth of the score — and MED12 happens
to be the easiest gene in the set (ρ = 0.793 for the reference). The
rows-per-gene curve accounts for roughly a third of the observed offset
directionally; the remainder is attributable to that weighting and to the
ten-row minimum interacting with small genes. The total offset is measured
empirically rather than decomposed analytically.

### 5.3 The correction

A predictor that cannot learn is an ideal control, in the sense a calibration
standard is in a laboratory: any movement in its score between two conditions is
measurement by construction.

```
offset     = azimuth(gene) − azimuth(random)
true drop  = (random − gene) + offset
```

Applied per seed, so the pairing is preserved:

```
model    raw drop          calibrated drop    signs
ridge    +0.004 ±0.039     +0.047 ±0.031      4/5
gbt      +0.007 ±0.032     +0.051 ±0.025      5/5
cnn      +0.050 ±0.050     +0.093 ±0.053      5/5
```

### 5.4 What this changes — RQ2

**The §4.2 conclusion is reversed.** Ridge is not unaffected by gene hold-out;
its loss was being cancelled almost exactly by the artifact. Every model loses
roughly 0.05 ρ to honest evaluation, and the CNN loses about twice that — so the
capacity story of §4.3 survives in a stronger form, now with all three models
showing a real drop rather than one.

Calibration also **tightened** the estimates (ridge ±0.039 → ±0.031), because
the artifact varied by seed and that variation was shared across models.
Removing a common distortion removes shared noise along with the bias.

### 5.5 The reference's own level

```
model      random split      gene split     evaluation
ridge      0.411 ±0.039     0.407 ±0.013    held out
gbt        0.447 ±0.032     0.440 ±0.011    held out
cnn        0.324 ±0.047     0.275 ±0.007    held out
azimuth    0.656 ±0.014     0.700 ±0.006    IN-SAMPLE
```

Azimuth leads the best held-out model by +0.260. **This is not evidence that
Azimuth is the better model.** Azimuth was fitted on this dataset, so its score
here is in-sample; the gap is the size of the advantage that scoring on one's
own training data confers. It is used in this study only for the *difference*
between splits, which is what makes it a valid control despite its inflated
level.

A like-for-like comparison would require retraining Azimuth with our gene folds
held out. Its archived Python 2 codebase makes that impractical — itself a
reproducibility finding, and part of why reproducibility is treated here as a
research question rather than an afterthought.

---

## 6. Reproducibility findings — RQ4

Three observations, none of which produced an error message.

### 6.1 Seed variation is the floor for any claim

Running the identical configuration across five seeds gives a spread of ±0.039
on the random split. A single run reporting 0.349 and another reporting 0.445
are the same experiment. Any difference smaller than roughly twice that spread
cannot be distinguished from luck, which is why every figure in this report
carries error bars and a count of how many seeds agreed on the sign.

The threshold itself — twice the measured noise — is a convention we chose, not
a property of the data. It is stated rather than assumed.

### 6.2 A shuffle that silently corrupted the fold assignment

Two machines produced different fold sizes from identical code. The cause:

```python
names = sizes.index.to_numpy()   # a VIEW of the Series index on some versions
rng.shuffle(names)               # shuffling it mutated the Series itself
```

`rng.shuffle` operates in place. Because `to_numpy()` returns a view rather than
a copy on some pandas versions, the shuffle scrambled the Series' own index,
severing the link between gene names and their row counts. Afterwards
`sizes['NF1']` returned MED12's count, the size-ordered packing was computed from
wrong numbers, and fold balancing collapsed (736, 216, 1373, 1180, 874 against
an ideal of ~875).

Nothing raised an exception. The results looked plausible and were wrong, and
they differed by environment. The fix removes the dependence on pandas
internals. It was caught only because two people ran the same code on two
machines — which is an argument for reproducibility checks being part of a
study rather than a courtesy to readers.

### 6.3 Deterministic and non-deterministic models do not reproduce alike

Ridge and gradient boosting reproduce exactly across machines. CNN scores move
by about ±0.01 between environments, because CPU threading changes the order of
floating-point accumulation and a neural network amplifies that difference. This
is worth stating plainly whenever a benchmark's conclusions rest on a neural
model: the same code, the same seed and the same data do not guarantee the same
number.

---

## 7. Discussion

### 7.1 For the practitioner

![Trust cards](results/figures/fig4_trust_cards.png)

The practical output is a **trust card** per model — the honest score, the
amount by which a random split would overstate it, and how much performance
survives on reduced data. On this dataset:

| model | honest ρ | random splits overstate by | keeps at 10% labels | use it when |
|---|---|---|---|---|
| ridge | 0.407 ±0.013 | +0.047 | 71% | a few hundred labels, or the rules must be readable |
| gbt | **0.440** ±0.011 | +0.051 | 61% | thousands of labels; best honest score here |
| cnn | 0.275 ±0.007 | +0.093 | 53% | not on this dataset |

The honest score is the headline because it answers the question actually being
asked — how will this perform on a gene nobody has studied yet.

### 7.2 For the benchmark designer

Three transferable lessons.

**A benchmark that varies the evaluation procedure makes the metric an
experimental variable.** Comparing two protocols assumes the measuring
instrument reads the same in both, and that assumption deserves a test rather
than an inheritance.

**A predictor that cannot learn is the cheapest available control.** Any
published model's stored outputs will do. Anything that moves for it is
measurement, not performance. In this study it cost nothing to run and overturned
a conclusion.

**Report the sign count alongside the effect size.** The CNN's drop never cleared
twice the noise, yet it held on five seeds out of five. Magnitude and consistency
answer different questions, and reporting only the first discards evidence.

### 7.3 On the human-centered framing

The project's connection to human-centered computing is not decoration. Three
ideas run through it.

*Calibrated trust* — people should rely on a model exactly as much as it
deserves. A leaky benchmark does not merely produce a wrong number; it produces
a confidence the model has not earned, and that confidence is spent as laboratory
time.

*Transparency* — a score means little without the conditions that produced it.
Every result here is reported with its split, its training size and its seed
spread, and the significance threshold is named as a choice.

*Accountability* — the pipeline is reproducible and the results table is written
as it is produced, so the claims can be rerun and contested rather than taken on
trust. The bug in §6.2 is in the record for the same reason: a reproducibility
study that hides its own reproducibility failure has not understood its subject.

---

## 8. Limitations and threats to validity

**Dataset size and balance.** 4,379 unique guides across 17 genes is small for
the claims being made, and MED12 alone is a fifth of it. With 17 groups, a
five-fold gene split tests only three or four genes at a time, and gene-level
difficulty varies enough (§4.2) that fold composition matters.

**Effect sizes remain modest.** The calibrated drops cluster around 0.05 with
seed spreads of 0.025–0.053. The gradient-boosted result clears twice its noise;
ridge and the CNN do not, and rest additionally on sign consistency. More seeds
would sharpen this and are cheap for the two deterministic models.

**The calibration assumes the artifact is model-independent.** The offset is
measured on one frozen predictor and applied to all three models. If the metric's
sample-size sensitivity interacts with a model's error distribution, the
correction will be approximate. A stronger design would calibrate against several
frozen predictors of differing quality.

**The reference comparison is not like-for-like**, for the reason given in §5.5.

**One split strategy was not exercised.** Holding out a whole drug screen — a
different experimental setup rather than a different gene — is implemented but
unused, because MED12 appears in two screens and that overlap needs handling
first.

**Scope.** This work evaluates computational prediction of recorded experimental
outcomes. It does not demonstrate that any predicted sequence is safe, effective
in patients, or suitable for clinical application.

---

## 9. Conclusion

Honest evaluation costs every model examined here about 0.05 Spearman, and a
conventional comparison conceals almost all of that loss behind a distortion in
the metric. Exact duplicates form a second leakage channel, smaller but ordered
the same way: both are worth almost nothing to a linear model and a great deal
to a convolutional one, which is the clearest evidence in this study that what
leakage buys a model is a function of its capacity to memorise. The distortion was found by scoring a predictor that cannot learn,
which also supplied the means to correct it — and the correction reversed the
study's earlier conclusion that a linear model was immune to gene hold-out.

The ranking of models proved stable across evaluation protocols but not across
training-set size, so the practical answer to "which model is best" on this
dataset is a question in return: how many labels do you have?

The broadest finding is methodological. A benchmark number is not
self-explanatory. The same three models, on the same data, told materially
different stories depending on how they were tested and how the result was
measured — and only one of those stories would survive contact with a new gene.

---

## Appendix A — Figures

| | |
|---|---|
| `results/figures/fig1_correction.png` | What honest evaluation costs each model, with the uncorrected value shown behind it |
| `results/figures/fig2_metric_artifact.png` | The frozen predictor's score against rows-per-gene; why the correction was needed |
| `results/figures/fig3_learning_curves.png` | Both splits side by side, with the crossover marked |
| `results/figures/fig4_trust_cards.png` | Per-model summary for a practitioner |

## Appendix B — Reproduction

```bash
pip install -r requirements.txt
python audit.py      # data audit
python phase2.py     # encoding + first model
python phase3.py     # random vs gene split
python phase4.py     # three models
python phase5.py     # full grid (~15 min, resumable)
python phase6.py     # reference and calibration
python phase7.py     # figures
```

`phase5.py` writes `results/runs.csv` incrementally and resumes if interrupted.
The complete output of a run from an empty results directory is reproduced in
the README appendix; every number in this report traces to it.

## Appendix C — Data

Doench et al. guide-activity measurements, distributed with Microsoft Research's
Azimuth repository (BSD-3-Clause). The dataset downloads itself on first run.
