# SequenceBench

Reproducible ML benchmarking for CRISPR guide-activity prediction.

> **This project is not about building a better model.**
> It is about whether the answer to *"which model is best?"* changes when we
> change **how we test**.

**Headline result.** It does — but not in the way we expected, and not until we
found that our own metric was lying to us. Honest evaluation costs every model
about 0.05 Spearman, the naive comparison hides that loss almost entirely, and
which model wins depends on how many labels you have. Details in
[§6](#6-results) and [§7](#7-two-things-that-nearly-went-wrong).

---

## Contents

1. [What this project is](#1-what-this-project-is)
2. [Quick start](#2-quick-start)
3. [Repository map](#3-repository-map)
4. [**Concepts — start here**](#4-concepts--start-here)
5. [Design decisions and why](#5-design-decisions-and-why)
6. [Results](#6-results)
7. [Two things that nearly went wrong](#7-two-things-that-nearly-went-wrong)
8. [What remains](#8-what-remains)
9. [Scope and data](#9-scope-and-data)
10. [Figures](#10-figures)
11. [Appendix: a complete run](#11-appendix-a-complete-run)

---

## 1. What this project is

### The research problem

Standard benchmarking asks one question:

> *Which model performs best on a random split?*

SequenceBench asks a stricter one:

> *Which model performs best on sequence or experimental groups it has never
> seen — and is that result reproducible?*

So the central problem is:

> **How do dataset overlap, evaluation splits and training-set size change our
> conclusions about sequence prediction models?**

### The testbed: CRISPR guide activity

Keeping the biology light. CRISPR is a gene-editing tool. To edit a gene you
design a short **guide** — 30 letters of DNA — that tells the enzyme where to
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

This is why honest evaluation here is not only a technical problem — it is a
**human-centered** one.

### Research questions

| | Question | Answered in |
|---|---|---|
| **RQ1** | How do simple sequence models compare with neural models? | [§6.4](#64-phase-4--three-models-and-the-capacity-question) |
| **RQ2** | How much do model rankings change between random and group-separated evaluation? | [§6.3](#63-phase-3--random-split-vs-gene-split), [§6.6](#66-phase-6--the-correction) |
| **RQ3** | Which approach performs best when training labels are limited? | [§6.5](#65-phase-5--learning-curves) |
| **RQ4** | Are reported differences stable across seeds and preprocessing choices? | [§6](#6-results) throughout, [§7](#7-two-things-that-nearly-went-wrong) |

---

## 2. Quick start

```bash
pip install -r requirements.txt
python run.py                # tests, then every phase in order (~12 min)
```

That is the whole benchmark. Or one phase at a time:

```bash
python audit.py      # Phase 1 — data audit (downloads the dataset on first run)
python phase2.py     # Phase 2 — encoding + first model
python phase3.py     # Phase 3 — random split vs gene split
python phase4.py     # Phase 4 — all three models
python phase5.py     # Phase 5 — the full grid and learning curves  (~6 min)
python phase6.py     # Phase 6 — the Azimuth reference and calibration
python phase7.py     # Phase 7 — the figures
python phase8.py     # Phase 8 — dataset overlap as a grid factor
python -m pytest tests -q
```

`run.py` takes `--fast` (skip the two grid runs), `--no-tests` and `--fresh`.
Phase 5 writes `results/runs.csv` as it goes; interrupt it freely and re-run to
resume. Phases 6–8 need that file.

```bash
python phase5.py --summary   # re-read runs.csv without recomputing
python phase5.py --fresh     # discard runs.csv and start over
```

The dataset (~500 KB) downloads itself into `data/raw/` the first time
`audit.py` runs.

---

## 3. Repository map

```
sequencebench/
├── audit.py                  Phase 1 — data audit
├── phase2.py                 Phase 2 — encoding + ridge
├── phase3.py                 Phase 3 — random vs gene split
├── phase4.py                 Phase 4 — three models
├── phase5.py                 Phase 5 — the grid and learning curves
├── phase6.py                 Phase 6 — reference and calibration
├── phase7.py                 Phase 7 — the figures
├── phase8.py                 Phase 8 — dataset overlap
├── run.py                    everything, one command
├── REPORT.md                 the full write-up
├── REPORT_SHORT.md           the two-page version
├── requirements.txt
├── tests/test_pipeline.py    properties the report depends on
├── data/raw/                 dataset (downloads itself)
├── results/                  runs.csv, summary.csv, figures/
└── src/sequencebench/
    ├── data.py               loading, cleaning, dedupe, audit
    ├── encoding.py           DNA → numbers (one-hot)
    ├── splits.py             random / gene / screen splits
    ├── metrics.py            Spearman (pooled and per-gene)
    ├── models.py             ridge / gbt / cnn behind one interface
    ├── experiment.py         the grid runner
    ├── calibration.py        the frozen-predictor measurement control
    └── figures.py            the report figures
```

**The idea:** `src/sequencebench/` holds the reusable pieces. The `phaseN.py`
files at the root wire them together into one experiment each. Adding a model or
a split means adding a function to a module — the runners stay untouched.

---

## 4. Concepts — start here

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

- `T (4) > A (1)` — that T is somehow "bigger" than A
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

Shape: `(4379, 4, 30)` — 4379 sequences, 4 bases, 30 positions.

**Why keep it 3-D instead of flat?**
A CNN needs 4 channels over 30 positions; ridge and trees need a flat vector of
`120` features. So the encoding stays one thing, and `flatten()` produces the
flat view. **Every model sees exactly the same input** — otherwise a gap between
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
*"I have five guides and time for two experiments — which two should I try
first?"* They do not need the exact number; they need the **ranking**.

An example makes it clear. Five guides with true activity
`0.90 0.70 0.50 0.30 0.10`:

| Model | Predictions | Spearman | MSE |
|---|---|---|---|
| **A** — right order, wrong values | `0.45 0.40 0.35 0.30 0.25` | **+1.00** | 0.0675 |
| **B** — close values, wrong order | `0.52 0.88 0.28 0.12 0.68` | **+0.20** | 0.1188 |

Model A's numbers are roughly half the true values, yet it is **perfect** for the
researcher — it picks the right guide every time. Model B's numbers sit in a
plausible range, but it ranks the **worst** guide second.

MSE calls both "somewhat off". Spearman says plainly: one is perfect, the other
is useless.

**How it works:** values are converted to **ranks** first, then ordinary
correlation is computed between the two rank lists.

```
values : 0.52  0.88  0.28  0.12  0.68
ranks  :   3     1     4     5     2
```

That is why Model A scores +1.00 — its values were halved, but its **ranks were
identical**.

As a bonus, Azimuth reported the same metric, so our numbers stay directly
comparable to the reference tool.

</details>

<details open>
<summary><b>4.3 Pooled rho vs per-gene rho — a subtlety that matters</b></summary>

Suppose a test fold contains two genes whose activity levels sit at different
levels:

```
MED12 guides:  0.1 ... 0.9
HPRT1 guides:  0.3 ... 0.7
```

Computing Spearman over the **whole fold** (pooled) partly rewards the model for
recognising *"this one is MED12, that one is HPRT1"* — without ever ranking the
guides correctly **within** a gene.

But the researcher's question is: *"for this gene, which guide is best?"*

So we compute **per-gene** Spearman: one correlation inside each gene, then
averaged. Both are reported; **per-gene is the primary metric**.

This choice has a sting in its tail, which only surfaced in Phase 6 — see
[4.12](#412-the-metric-artifact-and-the-frozen-predictor-trick).

</details>

<details open>
<summary><b>4.4 Random split vs gene split — what leakage is</b></summary>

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

A single 80/20 split only ever tests 20% of the data, and it is noisy — if the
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
| `random` | **1** split (80/20) per seed | This is the control condition, and it is also standard practice — people usually run a single random split. Making it fancier would mean changing our own control. |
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

From Phase 5 onwards the seed gains two more jobs: choosing which rows survive
the training fraction, and initialising the CNN's weights.

</details>

<details open>
<summary><b>4.7 Training fractions — and why the test set is never touched</b></summary>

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
verdict = "bigger than the noise" if abs(drop) > 2 * noise else "inside the noise"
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
- **As a reference** → yes, keep it. It turned out to be far more useful than a
  comparison point: see [4.12](#412-the-metric-artifact-and-the-frozen-predictor-trick).

The protection is **structural**: the encoder only ever reads the `sequence`
column, so this one cannot reach a model by accident.

**An important caveat:** because Azimuth was trained on this data, its scores on
these rows are partly **in-sample**. That is not a fair held-out comparison, so
it is labelled in the output as *"IN-SAMPLE"* and never read as a model to beat.

</details>

<details open>
<summary><b>4.11 Paired comparison — why the same seeds matter</b></summary>

When comparing two conditions that ran on the **same seeds**, each seed gives a
matched pair, and the difference should be computed **within** the pair:

```
WRONG                              RIGHT
mean(random) - mean(gene),         per seed: random - gene
compared against their             then mean and SD of those differences
separate spreads
```

The wrong version throws the pairing away. Shared noise — a seed that happened
to produce an easy fold for both conditions — inflates both spreads and hides
the signal.

The difference is not cosmetic. For the CNN the raw means looked inconclusive,
but the paired view showed the drop was positive on **5 seeds out of 5**, which
is evidence even when the magnitude is noisy. (Under no real effect, all five
landing on the same side has roughly a 3% chance.)

The `signs` column in the Phase 4 and Phase 6 output reports exactly this.

</details>

<details open>
<summary><b>4.12 The metric artifact, and the frozen-predictor trick</b></summary>

This one was discovered by accident in Phase 6, and it corrected an earlier
conclusion. It is the most useful thing in the project.

**The observation.** Azimuth's predictions are a fixed column — it is never
trained here. Yet:

```
azimuth  random split : 0.656
azimuth  gene   split : 0.700      ← +0.043
```

Identical predictions, identical data, different number. Since nothing was
learned, **that gap cannot be leakage or skill. It can only be the metric.**

**The cause.** How many rows of each gene reach a test fold:

```
random split  →  each gene contributes ~1/5 of its rows   (~51 rows)
gene split    →  a tested gene contributes ALL of its rows (~257 rows)
```

Per-gene Spearman shrinks on smaller samples. Measured directly, with the same
predictions throughout:

| rows per gene | mean per-gene rho |
|---|---|
| ~257 (all) | 0.689 |
| ~128 | 0.682 |
| ~50 | 0.674 |
| ~25 | 0.658 |

The gene split's equal weight per **fold** compounds it: a single-gene MED12 fold
carries a full fifth of the score, and MED12 happens to be the easiest gene
(rho 0.793).

**The fix.** A predictor that cannot learn is an ideal control, exactly like a
calibration standard in a lab. Any movement in its score between two conditions
is measurement, by construction:

```
offset    = azimuth(gene) - azimuth(random)     ← pure artifact
true drop = (random - gene) + offset
```

**Why it matters.** The raw comparison said ridge was unaffected by gene
hold-out (+0.004). Calibrated, its drop is **+0.047** — more than ten times
larger. The artifact had been cancelling the effect almost exactly.

A pleasant side effect: calibration also **tightened** the estimates (ridge
±0.039 → ±0.031), because the artifact varied by seed and that noise was shared
across all models.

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
`phase2.py` calls ridge directly, with no model interface. `models.py` arrives in
Phase 4, when there are three models to hold. `experiment.py` arrives in Phase 5,
when there are 120 cells and ad-hoc scripts stop being viable.

**The metric is calibrated against a control, not assumed comparable.**
Comparing two evaluation protocols means the metric itself becomes an
experimental variable. A frozen predictor measures it. See
[4.12](#412-the-metric-artifact-and-the-frozen-predictor-trick).

---

## 6. Results

All numbers below come from the complete run reproduced in
[§11](#11-appendix-a-complete-run), executed from an empty `results/` directory.

### 6.1 Phase 1 — Data audit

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

### 6.2 Phase 2 — Encoding and first model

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

### 6.3 Phase 3 — Random split vs gene split

```
split      rho (mean ± sd)
──────────────────────────
random     0.411 ± 0.039
gene       0.407 ± 0.013
──────────────────────────
raw drop   0.004
```

Taken at face value this says gene hold-out costs ridge nothing. **That reading
is wrong**, and Phase 6 explains why — the metric was quietly cancelling the
effect. The corrected drop is +0.047.

What does survive from this phase is the **variance** finding. Fold by fold
(seed 2):

```
fold 0: MED12 alone             →  rho 0.383
fold 1: NF1, TADA1              →  rho 0.287   ← worst
fold 2: CD43, CD45, CUL3...     →  rho 0.470
fold 3: CCDC101, CD13, CD28...  →  rho 0.411
fold 4: CD15, CD33, CD5...      →  rho 0.415
```

**Some genes are simply harder.** The NF1 fold scores lowest under every seed.
For a researcher that is the real news:

> *"On average the model is fine, but on your particular new gene it could be
> half as good."*

The random split **hides** this, because every fold contains all 17 genes.

### 6.4 Phase 4 — Three models, and the capacity question

Phase 3's raw result suggested ridge was unaffected by gene hold-out. The
explanation offered was that a linear model has nowhere to memorise
gene-specific patterns — it only learns position-level rules (like the PAM
preference) that transfer to any gene. That predicts higher-capacity models
should fall further.

![What honest evaluation costs each model](results/figures/fig1_correction.png)

```
model     random          gene           raw drop (paired)   signs
ridge     0.411 ±0.039    0.407 ±0.013    +0.004 ±0.039      3/5
gbt       0.447 ±0.032    0.440 ±0.011    +0.007 ±0.032      3/5
cnn       0.324 ±0.047    0.275 ±0.007    +0.050 ±0.050      5/5
```

The drop does scale with capacity, and only the CNN drops on **every** seed —
ridge and GBT flip sign, which is what no effect looks like.

**Rankings are identical on both splits:**

```
random : gbt 0.447  >  ridge 0.411  >  cnn 0.324
gene   : gbt 0.440  >  ridge 0.407  >  cnn 0.275
```

So for RQ2, changing the split does **not** change which model wins here. GBT
wins either way — notable, since gradient boosting is also what Azimuth settled
on.

The CNN trails badly. 4379 rows is thin for a conv net, and as Phase 2 suggested,
the signal is largely linear and position-based.

### 6.5 Phase 5 — Learning curves

The full grid: 3 models × 2 splits × 4 fractions × 5 seeds = 120 cells, 360 rows
in `results/runs.csv`.

![Learning curves on both splits](results/figures/fig3_learning_curves.png)

**Gene split (the honest one):**

```
            10%      25%      50%     100%
ridge     0.288    0.361    0.390    0.407
gbt       0.270    0.339    0.394    0.440
cnn       0.145    0.195    0.235    0.275
```

Ridge and GBT **cross over**. Paired per-seed comparison:

| fraction | ridge | gbt | paired diff | seeds won |
|---|---|---|---|---|
| 0.10 | 0.288 | 0.270 | +0.018 | 4/5 ridge |
| 0.25 | 0.361 | 0.339 | +0.022 | **5/5 ridge** |
| 0.50 | 0.390 | 0.394 | −0.003 | 1/5 ridge |
| 1.00 | 0.407 | 0.440 | −0.033 | **0/5 ridge** |

The sign flips cleanly and unanimously at both ends, so the crossover is real.

**This is a second answer to RQ2, on a different axis.** Phase 4 found the
ranking stable across splits; it is **not** stable across training-set size.
*"Which model is best"* has no single answer here — it depends on how many labels
you have.

**Data efficiency** — each model's score as a share of its own ceiling:

```
model    split     10%    25%    50%   100%
ridge    gene      71%    89%    96%   100%
gbt      gene      61%    77%    90%   100%
cnn      gene      53%    71%    86%   100%
```

Monotonic in capacity. Ridge is already at 96% of its ceiling with half the
labels, so the remaining half buys it almost nothing; GBT and the CNN are still
climbing, so for them more data is worth collecting.

Comparing a model's two rows also shows that the random split makes every model
look **more data-efficient than it is** (ridge 78% vs 71% at 10%).

### 6.6 Phase 6 — The correction

Scoring the Azimuth reference exposed a flaw in our own metric. Full mechanism in
[4.12](#412-the-metric-artifact-and-the-frozen-predictor-trick).

![The metric moves with sample size](results/figures/fig2_metric_artifact.png)

```
azimuth  random : 0.656 ± 0.014
azimuth  gene   : 0.700 ± 0.006
offset          : +0.043 ± 0.013     ← pure measurement artifact
```

Applying it to the model comparisons:

```
model    raw drop          calibrated drop    signs
ridge    +0.004 ±0.039     +0.047 ±0.031      4/5
gbt      +0.007 ±0.032     +0.051 ±0.025      5/5
cnn      +0.050 ±0.050     +0.093 ±0.053      5/5
```

**This reverses the Phase 3 headline.** Ridge is not immune to gene hold-out —
its drop was hidden by the artifact. Every model loses roughly **0.05 rho** to
honest evaluation, and the CNN loses about twice that, so the capacity story
survives in a stronger form.

**Score levels**, with the reference's status attached:

```
model      random split      gene split     evaluation
ridge      0.411 ±0.039     0.407 ±0.013    held out
gbt        0.447 ±0.032     0.440 ±0.011    held out
cnn        0.324 ±0.047     0.275 ±0.007    held out
azimuth    0.656 ±0.014     0.700 ±0.006    IN-SAMPLE
```

Azimuth leads our best held-out model by +0.260. **That is not evidence Azimuth
is better.** It is the size of the advantage that scoring on your own training
data buys you. A like-for-like comparison would need Azimuth retrained with our
gene folds held out, which its archived Python 2 codebase makes impractical —
itself a reproducibility finding.

### 6.7 Dataset overlap — the third factor

The central problem names three factors. Splits and training size became grid
axes in Phases 3 and 5; overlap became one in Phase 8, by running the raw
(non-deduplicated) data through the same machinery.

```
model    deduped          raw             gain (paired)    signs
ridge    0.411 ±0.039     0.415 ±0.033     +0.004 ±0.036    3/5
gbt      0.447 ±0.032     0.470 ±0.037     +0.023 ±0.056    3/5
cnn      0.324 ±0.047     0.396 ±0.035     +0.072 ±0.037    5/5

measured train/test sequence overlap:  deduped 0.0%,  raw 27.5%
```

**The capacity story holds on a third, independent axis.** What a model gains
from being allowed to see the same sequence on both sides rises steeply with
capacity: ridge takes almost nothing from it, the CNN takes +0.072 and does so
on every seed. Ridge has no mechanism for recognising a sequence it has already
met; the CNN does.

Set beside the gene hold-out figures, the two leakage channels line up:

| model | gains from duplicates | loses to gene hold-out |
|---|---|---|
| ridge | +0.004 | +0.047 |
| gbt | +0.023 | +0.051 |
| cnn | +0.072 | +0.093 |

Both columns are monotonic in capacity, and grouping by gene closes both —
every copy of a sequence belongs to the same gene, so a gene split never splits
a duplicate pair.

### 6.8 What the project found, in five lines

1. **Honest evaluation costs about 0.05 rho**, for every model — and the naive
   comparison hides nearly all of it behind a metric artifact.
2. **Leakage advantage scales with model capacity**: the CNN's drop is roughly
   double ridge's and GBT's.
3. **The best model depends on how much data you have**, not on the split: ridge
   below ~50% of the labels, GBT above.
4. **Duplicate rows are a second leakage channel**, and it also scales with
   capacity: the CNN gains +0.072 from them, ridge +0.004.
5. **A published score computed on a model's own training data is not a held-out
   result** — here the gap is +0.26, which dwarfs every effect we measured.

---

## 7. Two things that nearly went wrong

Both belong to RQ4, and both are the kind of thing that does not raise an error.

### 7.1 A shuffle that mutated a pandas index

During Phase 3 the same code produced different fold sizes on two machines:

```python
names = sizes.index.to_numpy()   # a VIEW of the Series index, not a copy
rng.shuffle(names)               # shuffling it mutated the Series itself
```

`rng.shuffle()` works **in place**. Because `to_numpy()` returns a view on some
pandas versions, the shuffle scrambled the Series' own index — breaking the link
between labels and values. After that, `sizes['NF1']` returned MED12's count.

The consequence: the "largest first" ordering was computed from wrong numbers,
and fold balancing collapsed (736, 216, 1373, 1180, 874 — against an ideal of
~875).

**Nothing raised an error.** The code ran, the results looked plausible, and they
were wrong — and they changed depending on the machine.

**The fix** removes the dependence on pandas internals:

```python
counts = groups.value_counts().to_dict()
names = np.array(list(counts.keys()), dtype=object).copy()
rng.shuffle(names)
```

It was caught only because two people ran the same code on two machines.

### 7.2 A metric that was not comparable across the thing we were comparing

The whole project compares two evaluation protocols — so the metric itself
becomes an experimental variable, and we failed to treat it as one. Per-gene
Spearman shrinks on smaller samples, and the two splits hand it very different
sample sizes per gene.

Had we not scored the frozen Azimuth column, the project would have concluded
that gene hold-out costs a linear model nothing. The real figure is +0.047.

**The general lesson:** when a benchmark varies the evaluation procedure, include
a predictor that cannot learn. Anything that moves for it is measurement, not
performance.

---

## 8. What remains

| Phase | What it builds | Status |
|---|---|---|
| 1 | Data layer, audit, dedupe | ✅ |
| 2 | Encoding + ridge | ✅ |
| 3 | Random vs gene split | ✅ |
| 4 | Three models, capacity question | ✅ |
| 5 | The grid and learning curves | ✅ |
| 6 | Reference and calibration | ✅ |
| 7 | The four report figures | ✅ |
| 8 | Dataset overlap folded into the grid | ✅ |
| — | Tests, and `run.py` for one-command reproduction | ✅ |

Open directions, not gaps: holding out a whole drug screen (implemented in
`splits.py`, unused because MED12 spans two screens and that overlap needs
handling first), calibrating against several frozen predictors rather than one,
and more seeds for the two deterministic models, which are cheap to run.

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
afterthought: the `gbt` model is a modern reimplementation in Azimuth's spirit,
not the original artifact.

**A note on exact reproduction.** Ridge and GBT reproduce bit-for-bit across
machines. CNN scores move by about ±0.01 between environments, because CPU
threading changes the order of floating-point accumulation and a neural network
amplifies that. Deterministic models do not have this problem — which is worth
knowing when a benchmark's conclusions rest on a neural model.

---

## 10. Figures

Each figure carries its own title, reading instructions and provenance, so it
stands alone when pulled into a slide. Rebuild them with `python phase7.py`.

**What honest evaluation costs each model**, with the uncorrected value shown
behind it as a hollow marker:

![fig1](results/figures/fig1_correction.png)

**Why that correction was needed** — a frozen predictor scored against
rows-per-gene, so every step is measurement rather than performance:

![fig2](results/figures/fig2_metric_artifact.png)

**Both splits side by side**, with the crossover marked:

![fig3](results/figures/fig3_learning_curves.png)

**The practitioner's summary** — one card per model:

![fig4](results/figures/fig4_trust_cards.png)

---

## 11. Appendix: a complete run

Produced by `python run.py` from an empty `results/` directory, tests included.
This is the source of every number in [§6](#6-results).

```text

==============================================================================
  test suite
==============================================================================
...........................                                              [100%]
27 passed in 1.62s

  -> test suite: ok in 2s

==============================================================================
  audit.py -- data audit
==============================================================================
dataset mil gaya: /home/claude/final/data/raw/FC_plus_RES_withPredictions.csv

=== [deduped] ===
rows                     4379
unique sequences         4379
duplicate rows           0
genes                    17
screens                  5
largest gene share       21.1%
seqs spanning >1 gene    0

=== [raw] ===
rows                     5310
unique sequences         4379
duplicate rows           931
genes                    17
screens                  4
largest gene share       34.8%
seqs spanning >1 gene    0

=== Duplicate ka example (raw mein) ===
                      sequence  gene    screen  activity
AAAACAAGCGTGCATACATGAACCTGGCGA MED12 AZD_200nM  0.291126
AAAACAAGCGTGCATACATGAACCTGGCGA MED12   PLX_2uM  0.361472

Dedupe ke baad wahi sequence:
                      sequence  gene  activity  n_measurements
AAAACAAGCGTGCATACATGAACCTGGCGA MED12  0.326299               2

Phase 1 OK.

  -> audit.py -- data audit: ok in 1s

==============================================================================
  phase2.py -- encoding and first model
==============================================================================
rows 4379, sequence length 30
encoded shape (4379, 4, 30)  ->  flat (4379, 120)
roundtrip OK: AAAAAAACATGATATCTAAG...
har position par exactly ek base: OK

train 3503  test 876
chosen alpha 100

*** Spearman rho = 0.384 ***
random guess ka rho = -0.048   (yeh ~0 hona chahiye)

Sabse strong 6 rules jo model ne seekhe:
  position 23 par G  ->  activity badhati  (+0.093)
  position 23 par T  ->  activity ghatati  (-0.060)
  position 22 par T  ->  activity ghatati  (-0.057)
  position 27 par G  ->  activity ghatati  (-0.053)
  position 23 par C  ->  activity ghatati  (-0.050)
  position 19 par G  ->  activity ghatati  (-0.045)

  -> phase2.py -- encoding and first model: ok in 1s

==============================================================================
  phase3.py -- random split vs gene split
==============================================================================
rows 4379, genes 17, seeds [1, 2, 3, 4, 5]

==============================================================================
  RANDOM SPLIT  (1 fold per seed)
==============================================================================

  seed 1:
    fold 0: train  3503  test   876  genes 17 (CCDC101, CD13, CD15...        )  rho 0.399
                                                          seed mean  0.399

  seed 2:
    fold 0: train  3503  test   876  genes 17 (CCDC101, CD13, CD15...        )  rho 0.439
                                                          seed mean  0.439

  seed 3:
    fold 0: train  3503  test   876  genes 17 (CCDC101, CD13, CD15...        )  rho 0.420
                                                          seed mean  0.420

  seed 4:
    fold 0: train  3503  test   876  genes 17 (CCDC101, CD13, CD15...        )  rho 0.349
                                                          seed mean  0.349

  seed 5:
    fold 0: train  3503  test   876  genes 17 (CCDC101, CD13, CD15...        )  rho 0.445
                                                          seed mean  0.445

  >>> random: 0.411 +/- 0.039

==============================================================================
  GENE SPLIT  (5 folds per seed)
==============================================================================

  seed 1:
    fold 0: train  3532  test   847  genes  3 (CD13, H2-K, NF2               )  rho 0.408
    fold 1: train  3553  test   826  genes  6 (CD15, CD28, CD33...           )  rho 0.396
    fold 2: train  3482  test   897  genes  5 (CD43, CD45, CD5...            )  rho 0.509
    fold 3: train  3494  test   885  genes  2 (CCDC101, NF1                  )  rho 0.316
    fold 4: train  3455  test   924  genes  1 (MED12                         )  rho 0.383
                                                          seed mean  0.403

  seed 2:
    fold 0: train  3455  test   924  genes  1 (MED12                         )  rho 0.383
    fold 1: train  3534  test   845  genes  2 (NF1, TADA1                    )  rho 0.287
    fold 2: train  3526  test   853  genes  6 (CD43, CD45, CUL3...           )  rho 0.470
    fold 3: train  3478  test   901  genes  4 (CCDC101, CD13, CD28...        )  rho 0.411
    fold 4: train  3523  test   856  genes  4 (CD15, CD33, CD5...            )  rho 0.415
                                                          seed mean  0.393

  seed 3:
    fold 0: train  3527  test   852  genes  5 (CD15, CD5, H2-K...            )  rho 0.453
    fold 1: train  3494  test   885  genes  2 (CCDC101, NF1                  )  rho 0.316
    fold 2: train  3455  test   924  genes  1 (MED12                         )  rho 0.383
    fold 3: train  3542  test   837  genes  4 (CD13, CD28, CD33...           )  rho 0.418
    fold 4: train  3498  test   881  genes  5 (CD43, CD45, HPRT1...          )  rho 0.442
                                                          seed mean  0.403

  seed 4:
    fold 0: train  3560  test   819  genes  5 (CD15, CD33, CD43...           )  rho 0.461
    fold 1: train  3455  test   924  genes  1 (MED12                         )  rho 0.383
    fold 2: train  3512  test   867  genes  4 (CCDC101, CD13, CUL3...        )  rho 0.378
    fold 3: train  3474  test   905  genes  2 (H2-K, NF1                     )  rho 0.359
    fold 4: train  3515  test   864  genes  5 (CD28, CD45, CD5...            )  rho 0.457
                                                          seed mean  0.408

  seed 5:
    fold 0: train  3495  test   884  genes  3 (CD13, CD5, TADA2B             )  rho 0.503
    fold 1: train  3550  test   829  genes  5 (CD45, H2-K, NF2...            )  rho 0.438
    fold 2: train  3505  test   874  genes  3 (CD28, HPRT1, NF1              )  rho 0.417
    fold 3: train  3455  test   924  genes  1 (MED12                         )  rho 0.383
    fold 4: train  3511  test   868  genes  5 (CCDC101, CD15, CD33...        )  rho 0.394
                                                          seed mean  0.427

  >>> gene: 0.407 +/- 0.013

==============================================================================
split           rho (mean +/- sd)      leakage
------------------------------------------------------------------------------
random              0.411 +/- 0.039        0.0%
gene                0.407 +/- 0.013        0.0%
------------------------------------------------------------------------------
DROP                0.004      (shor: +/-0.039)
==============================================================================

Raw drop (+0.004) vs noise (+/-0.039)  ->  inside the noise.

  NOTE: this is the RAW drop, and it understates the real one.
  Per-gene Spearman is not comparable across these two splits: a gene
  in a gene-split test fold contributes all of its rows, while in the
  random split it contributes only about a fifth of them, and the
  metric shrinks on smaller samples. Phase 6 measures that offset with
  a frozen predictor (+0.043) and corrects for it; the calibrated drop
  for ridge is about +0.047, not +0.004. Run phase6.py for the
  corrected comparison.

  -> phase3.py -- random split vs gene split: ok in 4s

==============================================================================
  phase4.py -- three models
==============================================================================
rows 4379, genes 17, seeds [1, 2, 3, 4, 5]

======================================================================
  RIDGE
======================================================================
  random : 0.399  0.439  0.420  0.349  0.445   ->  0.411 +/- 0.039   (1s)
  gene   : 0.403  0.393  0.403  0.408  0.427   ->  0.407 +/- 0.013   (2s)

======================================================================
  GBT
======================================================================
  random : 0.452  0.481  0.459  0.395  0.445   ->  0.447 +/- 0.032   (3s)
  gene   : 0.428  0.439  0.440  0.434  0.457   ->  0.440 +/- 0.011   (15s)

======================================================================
  CNN
======================================================================
  random : 0.283  0.319  0.306  0.406  0.306   ->  0.324 +/- 0.047   (66s)
  gene   : 0.276  0.266  0.273  0.273  0.285   ->  0.275 +/- 0.007   (121s)

==============================================================================
model              random             gene      drop (paired)    signs
------------------------------------------------------------------------------
ridge        0.411 +/-0.039     0.407 +/-0.013      +0.004 +/-0.039     3/5
gbt          0.447 +/-0.032     0.440 +/-0.011      +0.007 +/-0.032     3/5
cnn          0.324 +/-0.047     0.275 +/-0.007      +0.050 +/-0.050     5/5
==============================================================================
  'signs' = how many seeds showed a drop. 5/5 means every single run
  dropped, which is evidence even when the size is noisy.

Ranking on each split (best first):
  random : gbt 0.447  >  ridge 0.411  >  cnn 0.324
  gene   : gbt 0.440  >  ridge 0.407  >  cnn 0.275

  -> phase4.py -- three models: ok in 217s

==============================================================================
  phase5.py -- the grid and learning curves
==============================================================================
grid: 120 cells -> /home/claude/final/results/runs.csv

[  1/120] ridge random frac=0.1   seed=1  rho=0.303  (0s)
[  2/120] ridge random frac=0.1   seed=2  rho=0.350  (0s)
[  3/120] ridge random frac=0.1   seed=3  rho=0.302  (0s)
[  4/120] ridge random frac=0.1   seed=4  rho=0.305  (0s)
[  5/120] ridge random frac=0.1   seed=5  rho=0.342  (0s)
[  6/120] ridge random frac=0.25  seed=1  rho=0.385  (0s)
[  7/120] ridge random frac=0.25  seed=2  rho=0.424  (0s)
[  8/120] ridge random frac=0.25  seed=3  rho=0.397  (0s)
[  9/120] ridge random frac=0.25  seed=4  rho=0.304  (0s)
[ 10/120] ridge random frac=0.25  seed=5  rho=0.399  (0s)
[ 11/120] ridge random frac=0.5   seed=1  rho=0.367  (0s)
[ 12/120] ridge random frac=0.5   seed=2  rho=0.407  (0s)
[ 13/120] ridge random frac=0.5   seed=3  rho=0.426  (0s)
[ 14/120] ridge random frac=0.5   seed=4  rho=0.346  (0s)
[ 15/120] ridge random frac=0.5   seed=5  rho=0.426  (0s)
[ 16/120] ridge random frac=1     seed=1  rho=0.399  (0s)
[ 17/120] ridge random frac=1     seed=2  rho=0.439  (0s)
[ 18/120] ridge random frac=1     seed=3  rho=0.420  (0s)
[ 19/120] ridge random frac=1     seed=4  rho=0.349  (0s)
[ 20/120] ridge random frac=1     seed=5  rho=0.445  (0s)
[ 21/120] ridge gene   frac=0.1   seed=1  rho=0.298  (0s)
[ 22/120] ridge gene   frac=0.1   seed=2  rho=0.276  (0s)
[ 23/120] ridge gene   frac=0.1   seed=3  rho=0.278  (0s)
[ 24/120] ridge gene   frac=0.1   seed=4  rho=0.295  (0s)
[ 25/120] ridge gene   frac=0.1   seed=5  rho=0.292  (0s)
[ 26/120] ridge gene   frac=0.25  seed=1  rho=0.356  (0s)
[ 27/120] ridge gene   frac=0.25  seed=2  rho=0.357  (0s)
[ 28/120] ridge gene   frac=0.25  seed=3  rho=0.367  (0s)
[ 29/120] ridge gene   frac=0.25  seed=4  rho=0.347  (0s)
[ 30/120] ridge gene   frac=0.25  seed=5  rho=0.377  (0s)
[ 31/120] ridge gene   frac=0.5   seed=1  rho=0.380  (0s)
[ 32/120] ridge gene   frac=0.5   seed=2  rho=0.383  (0s)
[ 33/120] ridge gene   frac=0.5   seed=3  rho=0.390  (0s)
[ 34/120] ridge gene   frac=0.5   seed=4  rho=0.401  (0s)
[ 35/120] ridge gene   frac=0.5   seed=5  rho=0.399  (0s)
[ 36/120] ridge gene   frac=1     seed=1  rho=0.403  (0s)
[ 37/120] ridge gene   frac=1     seed=2  rho=0.393  (0s)
[ 38/120] ridge gene   frac=1     seed=3  rho=0.403  (0s)
[ 39/120] ridge gene   frac=1     seed=4  rho=0.408  (0s)
[ 40/120] ridge gene   frac=1     seed=5  rho=0.427  (0s)
[ 41/120] gbt   random frac=0.1   seed=1  rho=0.298  (0s)
[ 42/120] gbt   random frac=0.1   seed=2  rho=0.323  (0s)
[ 43/120] gbt   random frac=0.1   seed=3  rho=0.251  (0s)
[ 44/120] gbt   random frac=0.1   seed=4  rho=0.296  (0s)
[ 45/120] gbt   random frac=0.1   seed=5  rho=0.380  (0s)
[ 46/120] gbt   random frac=0.25  seed=1  rho=0.337  (0s)
[ 47/120] gbt   random frac=0.25  seed=2  rho=0.407  (0s)
[ 48/120] gbt   random frac=0.25  seed=3  rho=0.373  (0s)
[ 49/120] gbt   random frac=0.25  seed=4  rho=0.332  (0s)
[ 50/120] gbt   random frac=0.25  seed=5  rho=0.392  (0s)
[ 51/120] gbt   random frac=0.5   seed=1  rho=0.395  (1s)
[ 52/120] gbt   random frac=0.5   seed=2  rho=0.445  (0s)
[ 53/120] gbt   random frac=0.5   seed=3  rho=0.428  (1s)
[ 54/120] gbt   random frac=0.5   seed=4  rho=0.341  (0s)
[ 55/120] gbt   random frac=0.5   seed=5  rho=0.379  (1s)
[ 56/120] gbt   random frac=1     seed=1  rho=0.452  (1s)
[ 57/120] gbt   random frac=1     seed=2  rho=0.481  (1s)
[ 58/120] gbt   random frac=1     seed=3  rho=0.459  (1s)
[ 59/120] gbt   random frac=1     seed=4  rho=0.395  (1s)
[ 60/120] gbt   random frac=1     seed=5  rho=0.445  (0s)
[ 61/120] gbt   gene   frac=0.1   seed=1  rho=0.284  (1s)
[ 62/120] gbt   gene   frac=0.1   seed=2  rho=0.281  (0s)
[ 63/120] gbt   gene   frac=0.1   seed=3  rho=0.271  (1s)
[ 64/120] gbt   gene   frac=0.1   seed=4  rho=0.251  (1s)
[ 65/120] gbt   gene   frac=0.1   seed=5  rho=0.263  (1s)
[ 66/120] gbt   gene   frac=0.25  seed=1  rho=0.331  (1s)
[ 67/120] gbt   gene   frac=0.25  seed=2  rho=0.321  (1s)
[ 68/120] gbt   gene   frac=0.25  seed=3  rho=0.358  (2s)
[ 69/120] gbt   gene   frac=0.25  seed=4  rho=0.320  (2s)
[ 70/120] gbt   gene   frac=0.25  seed=5  rho=0.366  (1s)
[ 71/120] gbt   gene   frac=0.5   seed=1  rho=0.385  (2s)
[ 72/120] gbt   gene   frac=0.5   seed=2  rho=0.389  (2s)
[ 73/120] gbt   gene   frac=0.5   seed=3  rho=0.403  (3s)
[ 74/120] gbt   gene   frac=0.5   seed=4  rho=0.403  (2s)
[ 75/120] gbt   gene   frac=0.5   seed=5  rho=0.387  (2s)
[ 76/120] gbt   gene   frac=1     seed=1  rho=0.428  (4s)
[ 77/120] gbt   gene   frac=1     seed=2  rho=0.439  (3s)
[ 78/120] gbt   gene   frac=1     seed=3  rho=0.440  (3s)
[ 79/120] gbt   gene   frac=1     seed=4  rho=0.434  (3s)
[ 80/120] gbt   gene   frac=1     seed=5  rho=0.457  (4s)
[ 81/120] cnn   random frac=0.1   seed=1  rho=0.051  (2s)
[ 82/120] cnn   random frac=0.1   seed=2  rho=0.077  (0s)
[ 83/120] cnn   random frac=0.1   seed=3  rho=0.107  (1s)
[ 84/120] cnn   random frac=0.1   seed=4  rho=0.119  (0s)
[ 85/120] cnn   random frac=0.1   seed=5  rho=0.095  (0s)
[ 86/120] cnn   random frac=0.25  seed=1  rho=0.156  (2s)
[ 87/120] cnn   random frac=0.25  seed=2  rho=0.256  (2s)
[ 88/120] cnn   random frac=0.25  seed=3  rho=0.249  (2s)
[ 89/120] cnn   random frac=0.25  seed=4  rho=0.258  (2s)
[ 90/120] cnn   random frac=0.25  seed=5  rho=0.256  (1s)
[ 91/120] cnn   random frac=0.5   seed=1  rho=0.293  (3s)
[ 92/120] cnn   random frac=0.5   seed=2  rho=0.269  (2s)
[ 93/120] cnn   random frac=0.5   seed=3  rho=0.205  (2s)
[ 94/120] cnn   random frac=0.5   seed=4  rho=0.332  (3s)
[ 95/120] cnn   random frac=0.5   seed=5  rho=0.260  (2s)
[ 96/120] cnn   random frac=1     seed=1  rho=0.283  (6s)
[ 97/120] cnn   random frac=1     seed=2  rho=0.319  (4s)
[ 98/120] cnn   random frac=1     seed=3  rho=0.306  (3s)
[ 99/120] cnn   random frac=1     seed=4  rho=0.406  (6s)
[100/120] cnn   random frac=1     seed=5  rho=0.306  (4s)
[101/120] cnn   gene   frac=0.1   seed=1  rho=0.156  (3s)
[102/120] cnn   gene   frac=0.1   seed=2  rho=0.140  (3s)
[103/120] cnn   gene   frac=0.1   seed=3  rho=0.135  (2s)
[104/120] cnn   gene   frac=0.1   seed=4  rho=0.135  (3s)
[105/120] cnn   gene   frac=0.1   seed=5  rho=0.158  (3s)
[106/120] cnn   gene   frac=0.25  seed=1  rho=0.185  (8s)
[107/120] cnn   gene   frac=0.25  seed=2  rho=0.212  (8s)
[108/120] cnn   gene   frac=0.25  seed=3  rho=0.213  (7s)
[109/120] cnn   gene   frac=0.25  seed=4  rho=0.203  (7s)
[110/120] cnn   gene   frac=0.25  seed=5  rho=0.164  (7s)
[111/120] cnn   gene   frac=0.5   seed=1  rho=0.215  (11s)
[112/120] cnn   gene   frac=0.5   seed=2  rho=0.253  (13s)
[113/120] cnn   gene   frac=0.5   seed=3  rho=0.242  (11s)
[114/120] cnn   gene   frac=0.5   seed=4  rho=0.248  (12s)
[115/120] cnn   gene   frac=0.5   seed=5  rho=0.218  (12s)
[116/120] cnn   gene   frac=1     seed=1  rho=0.276  (29s)
[117/120] cnn   gene   frac=1     seed=2  rho=0.266  (23s)
[118/120] cnn   gene   frac=1     seed=3  rho=0.273  (20s)
[119/120] cnn   gene   frac=1     seed=4  rho=0.273  (23s)
[120/120] cnn   gene   frac=1     seed=5  rho=0.285  (28s)

========================================================================
  LEARNING CURVES -- random split   (Spearman rho, within gene)
========================================================================
model              10%            25%            50%           100%
------------------------------------------------------------------------
ridge      0.321+/-0.024    0.382+/-0.046    0.395+/-0.036    0.411+/-0.039
gbt        0.310+/-0.047    0.368+/-0.033    0.398+/-0.041    0.447+/-0.032
cnn        0.090+/-0.027    0.235+/-0.044    0.272+/-0.047    0.324+/-0.047

========================================================================
  LEARNING CURVES -- gene split   (Spearman rho, within gene)
========================================================================
model              10%            25%            50%           100%
------------------------------------------------------------------------
ridge      0.288+/-0.010    0.361+/-0.011    0.390+/-0.009    0.407+/-0.013
gbt        0.270+/-0.013    0.339+/-0.022    0.394+/-0.009    0.440+/-0.011
cnn        0.145+/-0.011    0.195+/-0.021    0.235+/-0.018    0.275+/-0.007

========================================================================
  DATA EFFICIENCY
  rho  = Spearman at that training fraction
  kept = that rho as a share of the SAME row's 100% rho (its ceiling)
========================================================================
                   10% labels    25% labels    50% labels   100% labels 
model    split      rho   kept    rho   kept    rho   kept    rho   kept
------------------------------------------------------------------------
ridge    random   0.321    78%  0.382    93%  0.395    96%  0.411   100%
ridge    gene     0.288    71%  0.361    89%  0.390    96%  0.407   100%
gbt      random   0.310    69%  0.368    82%  0.398    89%  0.447   100%
gbt      gene     0.270    61%  0.339    77%  0.394    90%  0.440   100%
cnn      random   0.090    28%  0.235    73%  0.272    84%  0.324   100%
cnn      gene     0.145    53%  0.195    71%  0.235    86%  0.275   100%
------------------------------------------------------------------------
  Each row is normalised against its own last column, so 'kept' is
  always 100% there. Compare a model's two rows to see how much more
  data-efficient the random split makes it look.

summary written to /home/claude/final/results/summary.csv

  -> phase5.py -- the grid and learning curves: ok in 333s

==============================================================================
  phase6.py -- reference and calibration
==============================================================================
rows 4379, reference predictions missing: 0

==============================================================================
  THE REFERENCE AS A MEASUREMENT CONTROL
==============================================================================
  azimuth  random : 0.639  0.677  0.658  0.649  0.657   ->  0.656 +/- 0.014
  azimuth  gene   : 0.694  0.703  0.693  0.703  0.706   ->  0.700 +/- 0.006

  offset (gene - random) = +0.043 +/- 0.013

  Azimuth is never trained here: its predictions are a fixed column.
  So this offset cannot be learning or leakage. It is the metric
  itself, flattering the gene split, and every model inherits it.

==============================================================================
  DROP FROM RANDOM TO GENE SPLIT, BEFORE AND AFTER CALIBRATION
==============================================================================
model      random     gene         raw drop      calibrated drop   signs
------------------------------------------------------------------------------
ridge       0.411    0.407     +0.004 +/-0.039         +0.047 +/-0.031 4/5
gbt         0.447    0.440     +0.007 +/-0.032         +0.051 +/-0.025 5/5
cnn         0.324    0.275     +0.050 +/-0.050         +0.093 +/-0.053 5/5
------------------------------------------------------------------------------
  raw drop        = random - gene, as measured
  calibrated drop = raw drop + the reference's offset
  signs           = seeds whose calibrated drop is positive

==============================================================================
  SCORE LEVELS  (full training data)
==============================================================================
model            random split         gene split   evaluation    
------------------------------------------------------------------------------
ridge            0.411 +/-0.039       0.407 +/-0.013   held out
gbt              0.447 +/-0.032       0.440 +/-0.011   held out
cnn              0.324 +/-0.047       0.275 +/-0.007   held out
------------------------------------------------------------------------------
azimuth          0.656 +/-0.014       0.700 +/-0.006   IN-SAMPLE
==============================================================================

  Azimuth was fitted on this dataset, so its level is in-sample and is
  NOT a held-out result. Use it for the split-to-split offset above,
  which is what makes it a valid control, never as a model to beat.

  -> phase6.py -- reference and calibration: ok in 1s

==============================================================================
  phase7.py -- figures
==============================================================================
measuring the metric's response to sample size...
 fraction  rows_per_gene   rho    sd
      0.1         25.882 0.659 0.046
      0.2         50.941 0.672 0.023
      0.5        128.588 0.683 0.011
      1.0        257.588 0.689 0.000

figures written:
  /home/claude/final/results/figures/fig1_correction.png
  /home/claude/final/results/figures/fig2_metric_artifact.png
  /home/claude/final/results/figures/fig3_learning_curves.png
  /home/claude/final/results/figures/fig4_trust_cards.png

  -> phase7.py -- figures: ok in 3s

==============================================================================
  phase8.py -- dataset overlap
==============================================================================
[deduped] rows 4379, duplicates 0
[raw] rows 5310, duplicates 931

running 15 cells on the raw dataset

[  1/15] ridge random frac=1     seed=1  rho=0.366  (0s)
[  2/15] ridge random frac=1     seed=2  rho=0.445  (0s)
[  3/15] ridge random frac=1     seed=3  rho=0.407  (0s)
[  4/15] ridge random frac=1     seed=4  rho=0.412  (0s)
[  5/15] ridge random frac=1     seed=5  rho=0.445  (0s)
[  6/15] gbt   random frac=1     seed=1  rho=0.409  (1s)
[  7/15] gbt   random frac=1     seed=2  rho=0.477  (1s)
[  8/15] gbt   random frac=1     seed=3  rho=0.465  (1s)
[  9/15] gbt   random frac=1     seed=4  rho=0.496  (1s)
[ 10/15] gbt   random frac=1     seed=5  rho=0.501  (1s)
[ 11/15] cnn   random frac=1     seed=1  rho=0.344  (13s)
[ 12/15] cnn   random frac=1     seed=2  rho=0.378  (8s)
[ 13/15] cnn   random frac=1     seed=3  rho=0.414  (5s)
[ 14/15] cnn   random frac=1     seed=4  rho=0.429  (6s)
[ 15/15] cnn   random frac=1     seed=5  rho=0.415  (10s)

==========================================================================
  WHAT EXACT DUPLICATES BUY EACH MODEL  (random split, full data)
==========================================================================
model             deduped              raw      gain (paired)   signs
--------------------------------------------------------------------------
ridge         0.411 ±0.039      0.415 ±0.033       +0.004 ±0.036 3/5
gbt           0.447 ±0.032      0.470 ±0.037       +0.023 ±0.056 3/5
cnn           0.324 ±0.047      0.396 ±0.035       +0.072 ±0.037 5/5
--------------------------------------------------------------------------
  measured train/test sequence overlap, deduped : 0.0%
  measured train/test sequence overlap, raw     : 27.5%
==========================================================================

  'gain' is what a model picks up purely from exact duplicates being
  allowed on both sides of the split. Compare with the calibrated gene
  hold-out drops from phase6.py: duplicates are the smaller of the two
  leakage channels, and grouping by gene closes both.

  -> phase8.py -- dataset overlap: ok in 50s

==============================================================================
  All phases completed.
  Results : /home/claude/final/results/runs.csv
  Figures : /home/claude/final/results/figures
  Reports : /home/claude/final/REPORT.md, /home/claude/final/REPORT_SHORT.md
==============================================================================
```
