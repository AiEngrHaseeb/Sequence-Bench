# SequenceBench

Reproducible ML benchmarking for CRISPR guide-activity prediction.

> **This project is not about building a better model.**
> It is about whether the answer to *"which model is best?"* changes when we
> change **how we test**.

---

## Contents

1. [What this project is](#1-what-this-project-is)
2. [Quick start](#2-quick-start)
3. [Repository map](#3-repository-map)
4. [**Concepts — start here**](#4-concepts-{start-here})
5. [Design decisions and why](#5-design-decisions-and-why)
6. [Results so far](#6-results-so-far)
7. [A real bug we found](#7-a-real-bug-we-found)
8. [What remains](#8-what-remains)
9. [Scope and data](#9-scope-and-data)

---

## 1. What this project is

### The research problem

Standard benchmarking asks one question:

> *Which model performs best on a random split?*

SequenceBench asks a stricter one:

> *Which model performs best on sequence or experimental groups it has never
> seen and is that result reproducible?*

So the central problem is:

> **How do dataset overlap, evaluation splits and training-set size change our
> conclusions about sequence prediction models?**

### The testbed: CRISPR guide activity

Keeping the biology light. CRISPR is a gene-editing tool. To edit a gene we
design a short **guide** (30 letters of DNA) that tells the enzyme where to
cut. Some guides work very well, others barely work at all.

Labs have measured the activity of thousands of guides. From an ML point of view
this becomes a plain task:

```
sequence (30 letters)  ──►  model  ──►  activity score (0 to 1)
```

That is **regression on strings**.

### Who reads this number

A researcher deciding **which guide to test in the lab next week**. Lab
experiments take weeks and cost real money. If the model is overconfident, that
time is spent on the wrong guide.

This is why honest evaluation here is not only a technical problem, it is a
**human-centered** one.

### Research questions

| | Question |
|---|---|
| **RQ1** | How do simple sequence models compare with neural models? |
| **RQ2** | How much do model rankings change between random and group-separated evaluation? |
| **RQ3** | Which approach performs best when training labels are limited? |
| **RQ4** | Are reported differences stable across seeds and preprocessing choices? |

---

## 2. Quick start

```bash
pip install -r requirements.txt

python audit.py      # Phase 1 > data audit (downloads the dataset on first run)
python phase2.py     # Phase 2 > encoding + first model
python phase3.py     # Phase 3 > random split vs gene split
```

The dataset (~500 KB) downloads itself into `data/raw/` the first time
`audit.py` runs.

---

## 3. Repository map

```
sequencebench/
├── audit.py                  Phase 1 runner (data audit)
├── phase2.py                 Phase 2 runner (encoding + ridge)
├── phase3.py                 Phase 3 runner (random vs gene split)
├── requirements.txt
├── data/raw/                 dataset (gitignored, downloads itself)
└── src/sequencebench/
    ├── data.py               loading, cleaning, dedupe, audit
    ├── encoding.py           DNA → numbers (one-hot)
    ├── splits.py             random / gene / screen splits
    └── metrics.py            Spearman (pooled and per-gene)
```

**The idea:** `src/sequencebench/` holds the reusable pieces. The `phaseN.py`
files at the root wire them together into one experiment. Adding a model or a
split means adding a function to a module but the runners stay untouched.

---

## 4. Concepts (start here)

This section answers the questions that came up while building the project. Each
one is self-contained, so you can read whichever you need.

<details open>
<summary><b>4.1 How do you turn DNA into numbers? (one-hot encoding)</b></summary>

A model cannot read letters. The first idea that comes to mind is:

```
A = 1,  C = 2,  G = 3,  T = 4
```

**This is wrong.** Numbers carry order and distance, so this encoding tells the
model two lies:

- `T (4) > A (1)` that T is somehow "bigger" than A
- `C (2)` and `G (3)` are close together, while `A (1)` and `T (4)` are far apart

In reality the four bases are just **distinct categories**. None is larger, none
is nearer to another.

**One-hot** gives each letter its own column of four numbers:

```
A → [1, 0, 0, 0]
C → [0, 1, 0, 0]
G → [0, 0, 1, 0]
T → [0, 0, 0, 1]
```

Now all four are equidistant, and no false ordering is implied.

A full sequence (30 positions) becomes a matrix:

```
        pos0  pos1  pos2  pos3 ...
seq:     A     C     G     T
  A  [   1     0     0     0  ...]
  C  [   0     1     0     0  ...]
  G  [   0     0     1     0  ...]
  T  [   0     0     0     1  ...]
```

Shape: `(4379, 4, 30)`  4379 sequences, 4 bases, 30 positions.

**Why keep it 3-D instead of flat?**
A CNN needs 4 channels over 30 positions; ridge and trees need a flat vector of
`120` features. So the encoding stays one thing, and `flatten()` produces the
flat view. **Every model sees exactly the same input**, otherwise a gap between
two models would no longer be a statement about the models, but about their
features.

**Unknown letters** (`N` and friends) become an all-zero column rather than a
guessed base. Telling the model "unknown" is better than telling it something
false.

</details>

<details open>
<summary><b>4.2 What is rho (ρ)? Why Spearman and not MSE?</b></summary>

`ρ` is simply the symbol for **Spearman correlation** (the Greek letter "rho").

```
-1.0 ──────── 0.0 ──────── +1.0
reversed      random       perfect
              (useless)
```

**Spearman measures order, not values.** The researcher's real question is:
*"I have five guides and time for two experiments but which two should I try
first?"* They do not need the exact number; they need the **ranking**.

An example makes it clear. Five guides with true activity
`0.90 0.70 0.50 0.30 0.10`:

| Model | Predictions | Spearman | MSE |
|---|---|---|---|
| **A** (right order, wrong values) | `0.45 0.40 0.35 0.30 0.25` | **+1.00** | 0.0675 |
| **B** (close values, wrong order) | `0.52 0.88 0.28 0.12 0.68` | **+0.20** | 0.1188 |

Model A's numbers are roughly half the true values, yet it is **perfect** for the
researcher as it picks the right guide every time. Model B's numbers sit in a
plausible range, but it ranks the **worst** guide second.

MSE calls both "somewhat off". Spearman says plainly: one is perfect, the other
is useless.

**How it works:** values are converted to **ranks** first, then ordinary
correlation is computed between the two rank lists.

```
values : 0.52  0.88  0.28  0.12  0.68
ranks  :   3     1     4     5     2
```

That is why Model A scores +1.00, its values were halved, but its **ranks were
identical**.

As a bonus, Azimuth reported the same metric, so our numbers stay directly
comparable to the reference tool.

</details>

<details open>
<summary><b>4.3 Pooled rho vs per-gene rho (a subtlety that matters)</b></summary>

Suppose a test fold contains two genes whose activity levels sit at different
levels:

```
MED12 guides:  0.1 ... 0.9
HPRT1 guides:  0.3 ... 0.7
```

Computing Spearman over the **whole fold** (pooled) partly rewards the model for
recognising *"this one is MED12, that one is HPRT1"* without ever ranking the
guides correctly **within** a gene.

But the researcher's question is: *"for this gene, which guide is best?"*

So we compute **per-gene** Spearman: one correlation inside each gene, then
averaged. Both are reported; **per-gene is the primary metric**.

</details>

<details open>
<summary><b>4.4 Random split vs gene split (what leakage is)</b></summary>

**Random split:** shuffle the rows, cut 80/20. This is the ordinary approach.

The problem: if two near-identical sequences land on opposite sides of the split,
the model has effectively already seen the answer. It is not predicting, it is
**recalling**. The score comes out falsely high. This is **data leakage**.

An analogy: a student who saw the exam paper beforehand. The grade looks
excellent, but it tells you nothing about what they learned.

**Gene split (group split):** we partition whole **genes**, not rows.

```
Random split:
  fold 0 test = [some MED12 rows, some CD13 rows, some NF1 rows...]
  ↑ every gene appears in training AND in testing

Gene split:
  fold 0 test = [all of MED12]
  fold 1 test = [all of NF1, all of TADA1]
  ↑ a gene in the test set appears nowhere in training
```

This is much closer to real use, where a researcher wants predictions for a
**new** gene.

**We measure leakage rather than assume it.** `overlap_report()` in `splits.py`
reports what fraction of test rows had their exact sequence in training. So
"the random split leaks" is a **column in the results**, not a claim in the
write-up.

</details>

<details open>
<summary><b>4.5 What are folds, and why do the two splits use different structures?</b></summary>

A single 80/20 split only ever tests 20% of the data, and it is noisy and if the
easy rows happen to land in the test set the score goes up, and vice versa.

**k-fold** gives every row a turn:

```
fold 0:  [TEST][───────── train ─────────]
fold 1:  [train][TEST][────── train ─────]
fold 2:  [─ train ─][TEST][─── train ────]
fold 3:  [────── train ──────][TEST][train]
fold 4:  [───────── train ─────────][TEST]
```

**In this project:**

| split | structure | why |
|---|---|---|
| `random` | **1** split (80/20) per seed | This is the control condition, and it is also standard practice. People usually run a single random split. Making it fancier would mean changing our own control. |
| `gene` | **5** folds per seed | There are 17 genes. Holding out three or four of them once would leave us blind to what happens on the other thirteen. Every gene needs a turn. |

</details>

<details open>
<summary><b>4.6 What does the seed control?</b></summary>

The seed is the randomness knob. It controls a **different thing** in each split:

| split | what the seed decides |
|---|---|
| `random` | which 876 rows become the test set |
| `gene` | which gene goes into which fold |

Changing the seed reshapes the entire gene partition:

```
SEED 1                          SEED 2
  fold 0: [CD13, H2-K, NF2]       fold 0: [MED12]
  fold 1: [CD15, CD28, CD33...]   fold 1: [NF1, TADA1]
  fold 2: [CD43, CD45, CD5...]    fold 2: [CD43, CD45, CUL3...]
```

Fold 0 under seed 1 and fold 0 under seed 2 are **two completely different
exams**.

**Counting the runs:**

```
RANDOM:  seed 1 → 1 split → 1 number
         ...
         seed 5 → 1 split → 1 number          =  5 runs,  5 numbers

GENE:    seed 1 → 5 folds → averaged → 1 number
         ...
         seed 5 → 5 folds → averaged → 1 number   =  25 runs,  5 numbers
```

Both end up with **five numbers**, which is what makes the comparison fair.

**In Phase 4 the seed gains two more jobs:** choosing which rows survive the
training fraction, and initialising the CNN's weights.

</details>

<details open>
<summary><b>4.7 Training fractions (and why the test set is never touched)</b></summary>

For RQ3 we shrink the training set (10%, 25%, 50%, 100%) to see which model holds
up when labels are scarce. Lab data is expensive, so this is a real question.

**The order of operations:**

```
STEP 1 — split: all data into two parts

   ┌──────────────────────────────┬──────────────┐
   │        TRAIN  3503           │  TEST  876   │
   └──────────────────────────────┴──────────────┘

STEP 2 — fraction (say 0.25): only TRAIN shrinks

   ┌───────┐                        ┌──────────────┐
   │ 875   │  ← 25% of 3503         │  TEST  876   │  ← untouched
   └───────┘                        └──────────────┘

STEP 3 — fit on 875, score on 876
```

**Why not shrink the test set too:** if we did, and the score dropped at 10%, we
could not say **why** — less training data, or a different test set? Both causes
would be in play at once.

**Change one thing at a time.** With the test set fixed, every point on the
learning curve is measured against the same exam; only the amount of study
changes.

</details>

<details open>
<summary><b>4.8 What is the deal with deduplication?</b></summary>

The raw file contains the same guide several times — once per drug screen:

```
sequence                         gene    drug         score
AAAACAAGCGTGCATACATGAACCTGGCGA   MED12   AZD_200nM    0.291
AAAACAAGCGTGCATACATGAACCTGGCGA   MED12   PLX_2uM      0.361
```

There are **931 such extra rows**. A random split can put them on both sides —
that is leakage.

**Deduplication** collapses them into one row, averaging the measurements:

```
AAAACAAGCGTGCATACATGAACCTGGCGA   MED12   0.326   (n_measurements=2)
```

**But here is the real point:** deduplication is not always on. It is a
**switch**:

```python
load_dataset(path, dedupe=True)   # clean data — all headline results use this
load_dataset(path, dedupe=False)  # dirty data — on purpose
```

**Why keep both?** The research question is *"how does dataset overlap change our
conclusions?"*

If duplicates were quietly deleted, all we could say is "we cleaned it". Now it
can be **measured**:

```
deduped + random split  →  rho 0.411,  leakage  0.0%
raw     + random split  →  rho 0.415,  leakage 27.5%
```

**Do not hide the problem — control it and measure it.** That is the thinking
behind the whole project.

</details>

<details open>
<summary><b>4.9 The "noise" — did we choose it or measure it?</b></summary>

**We measured it.** The `±0.039` is not a number anyone picked:

```
random split, 5 seeds:
   0.399   0.439   0.420   0.349   0.445
   ──────────────────────────────────────
   mean = 0.411      std = 0.039    ← this is the "noise"
```

It is simply the standard deviation of those five numbers. It says: *"re-run this
same experiment and the answer will move by roughly 0.039."*

**One thing we did choose, though:**

```python
verdict = "REAL difference" if abs(drop) > 2 * noise else "within noise"
```

That `2 ×` is **our decision**, not a measurement. The common convention in
science is that a difference should exceed twice the noise before you trust it.
Some use 1.5, some use 3.

| Quantity | Where it comes from |
|---|---|
| rho = 0.411 | **measured** |
| noise = ±0.039 | **measured** (SD across 5 seeds) |
| "real if greater than 2×" | **our choice** (a convention) |

This distinction belongs in the report — it is part of being transparent about
how a number was produced.

</details>

<details open>
<summary><b>4.10 Azimuth's <code>predictions</code> column — why drop it, and why keep it</b></summary>

The dataset ships with a column holding Azimuth's own predictions. Two separate
things are true about it:

- **As a feature** → never. Azimuth was trained on this same data, so feeding its
  output back in is handing the model the answer.
- **As a reference** → yes, keep it. At the end we can compare how Azimuth
  performs against our models.

The protection is **structural**: the encoder only ever reads the `sequence`
column, so this one cannot reach a model by accident.

**An important caveat for the report:** because Azimuth was trained on this data,
its scores on these rows are partly **in-sample**. That is not a fair held-out
comparison, so it must be labelled honestly as
*"Azimuth (in-sample reference, not a held-out score)"*.

Which is, of course, the same leakage story the whole project is about.

</details>

---

## 5. Design decisions and why

**Leakage control lives in the data layer, not the split layer.**
By the time you are splitting, duplicates are already baked into the rows — no
clever split can undo them. So cleaning happens first, and as a switch, so that
overlap stays a controllable variable.

**Assumptions the method depends on are verified, not trusted.**
The entire gene-split argument rests on *one sequence belongs to one gene*. If
that were false, grouping by gene would not remove the overlap. So
`load_dataset()` **checks it** and raises a `ValueError` if violated. (On this
data: 0 violations.)

**The target is a within-gene rank.**
Raw activity is measured on different scales per gene and per screen, so raw
values are not comparable across genes. `score_drug_gene_rank` puts every gene on
the same 0–1 scale, and it matches the decision the model supports: *which guide
do I test first?*

**Gene folds are balanced and seed-dependent.**
One gene (MED12) holds about 21% of the data on its own. Naive assignment
produces wildly uneven folds whose scores are not comparable. But sorting purely
by size makes the seed irrelevant. The fix is **randomised restarts**: generate
200 random orders from the seed, pack each greedily, and keep the most balanced
one. Both properties hold — fold sizes land between 819 and 924 (ideal ~875), and
each seed produces a genuinely different partition.

**The random split is deliberately simple.**
It is the control condition and the standard practice. Improving it would mean
changing the very thing we are comparing against.

**Abstraction is introduced when it is earned.**
`phase2.py` calls ridge directly, with no model interface. The interface arrives
in Phase 4, when there are three models to hold. Not before.

---

## 6. Results so far

### Phase 1 — Data audit

```
                        deduped     raw
rows                       4379    5310
unique sequences           4379    4379
duplicate rows                0     931
genes                        17      17
largest gene share        21.1%   34.8%   (MED12)
seqs spanning >1 gene         0       0   ← assumption verified
```

931 duplicate rows exist, and MED12 alone accounts for roughly a third of the raw
data. Both facts shape the evaluation design.

### Phase 2 — Encoding and first model

```
encoded shape (4379, 4, 30)  →  flat (4379, 120)
Ridge + random split (seed 1)  →  rho = 0.384
random guess (control)         →  rho = -0.048   ← ~0, as it should be
```

**Always keep a baseline that is supposed to fail.** If the random guess had also
scored 0.3, that would mean a bug in the scoring code.

#### What the model learned

Ridge learns 120 weights — one per base per position. The strongest ones:

```
position 23 with G  →  activity INCREASES  (+0.093)
position 23 with T  →  activity decreases  (-0.060)
position 23 with C  →  activity decreases  (-0.050)
```

Why is position 23 so influential? Checking the data:

```
position 25 : G  100%   ← always
position 26 : G  100%   ← always
```

That is the **PAM site** (NGG) — the signal that tells the CRISPR enzyme where to
cut. So the 30mer is laid out as:

```
[0-3]      [4 ─────── 23]      [24-26]    [27-29]
4nt        20nt guide          N G G      3nt
context                        PAM
                    ↑
            position 23 = directly adjacent to the PAM
```

**The model discovered on its own that the base next to the PAM matters most** —
a well-known finding in the CRISPR literature (G favourable, C/T unfavourable at
the PAM-proximal position). It was never given this information.

This matters twice over: as a **sanity check** (the model is learning real
biology, not noise) and as a **reportable finding**.

### Phase 3 — Random split vs gene split

```
split      rho (mean ± sd)    leakage
───────────────────────────────────────
random     0.411 ± 0.039        0.0%
gene       0.407 ± 0.013        0.0%
───────────────────────────────────────
DROP       0.004               (noise: ±0.039)
```

**The drop is ten times smaller than the noise → not a real difference.**

#### The hypothesis was wrong — and that is a good thing

The initial expectation was *"scores will drop under group splits."* For ridge,
they **did not**. That is an honest finding, and it is exactly what the project
set out to do: *measure instead of assuming.*

**But why didn't they drop?** Recall what ridge learned — `position 23 with G`.
That rule is **not gene-specific**. It is PAM-proximal biology, true for every
gene, because the CRISPR enzyme works the same way everywhere.

So ridge has **nothing gene-specific to memorise**. It only learns 120
position-level rules that transfer to any gene.

**This yields a sharper hypothesis:**

> The drop should grow with model **capacity**. Ridge has no room to memorise
> gene-specific patterns — a CNN and gradient boosting do.

Phase 4 will test it. This is also why RQ1 and RQ2 are now linked: the question
is no longer just "who wins", but **"which model benefits from leakage."**

#### The real difference is in the variance

Fold by fold (seed 2):

```
fold 0: MED12 alone             →  rho 0.383
fold 1: NF1, TADA1              →  rho 0.287   ← worst
fold 2: CD43, CD45, CUL3...     →  rho 0.470
fold 3: CCDC101, CD13, CD28...  →  rho 0.411
fold 4: CD15, CD33, CD5...      →  rho 0.415
```

**Some genes are simply harder.** The NF1 fold scores lowest under every seed
(0.287–0.359). MED12 alone always lands on 0.383.

For a researcher, that is the real news:

> *"On average the model is fine, but on your particular new gene it could be
> half as good."*

The random split **hides** this, because every fold contains all 17 genes. This
will be the most valuable part of the trust cards.

---

## 7. A real bug we found

During Phase 3 the same code produced different fold sizes on two machines. The
cause was in `splits.py`:

```python
names = sizes.index.to_numpy()   # a VIEW of the Series index, not a copy
rng.shuffle(names)               # shuffling it mutated the Series itself
```

`rng.shuffle()` works **in place**. Because `to_numpy()` returns a view on some
pandas versions, the shuffle scrambled the Series' own index — breaking the link
between labels and values. After that, `sizes['NF1']` returned MED12's count.

The consequence: the "largest first" ordering was computed from wrong numbers,
and the fold balancing collapsed (736, 216, 1373, 1180, 874 — against an ideal of
~875).

**Nothing raised an error.** The code ran, the results looked plausible, and they
were wrong — and they changed depending on the machine.

**The fix** removes the dependence on pandas internals entirely:

```python
counts = groups.value_counts().to_dict()
names = np.array(list(counts.keys()), dtype=object).copy()
rng.shuffle(names)
```

This is precisely what RQ4 is about: a silent bug that yields different results in
different environments, caught only because two people ran the same code on two
machines.

---

## 8. What remains

| Phase | What gets built | For which RQ |
|---|---|---|
| ~~1~~ | ~~Data layer, audit, dedupe~~ | ✅ |
| ~~2~~ | ~~Encoding + ridge~~ | ✅ |
| ~~3~~ | ~~Random vs gene split~~ | ✅ **RQ2** |
| **4** | `models.py` + `experiment.py` — gradient boosting, CNN, and the fraction axis | **RQ1, RQ3** |
| **5** | `report.py` — four figures and the trust cards | all |
| **6** | `tests/` + `run.py` — one-command reproducibility | **RQ4** |

**Phase 4 is the critical one.** It tests whether higher-capacity models do show
the drop under the gene split.

---

## 9. Scope and data

**Scope.** This benchmark evaluates **computational prediction of recorded
experimental outcomes**. It does not demonstrate that any predicted sequence is
safe, effective in patients, or suitable for clinical application.

**Data.** Guide-activity measurements from Doench et al., as distributed with
Microsoft Research's [Azimuth](https://github.com/MicrosoftResearch/Azimuth)
repository (`azimuth/data/FC_plus_RES_withPredictions.csv`, BSD-3-Clause).

The original Azimuth package is **archived and targets Python 2**. That is itself
part of why reproducibility is a research question here rather than an
afterthought: Phase 4's `gbt` model will be a modern reimplementation in
Azimuth's spirit, not the original artifact.
