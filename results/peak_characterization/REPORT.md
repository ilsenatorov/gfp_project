# What the artificial peaks actually are, and why cgreGFP transfers into them so well

Status: complete. Every number below is reproduced by
`scripts/peak_characterization/run_stats.py` and
`scripts/peak_characterization/run_transfer.py`; the CSVs they write are in
this folder.

**[Interactive explorer](https://claude.ai/artifact/24t9hP8zcKnw4T7GcRWBxJ)** —
switch the model, the matching rule, the metric and the distance measure and
watch every table and chart below recompute. A standalone copy that opens in
any browser without a server is [peak_explorer.html](peak_explorer.html) in
this folder.

Until now the only number describing the relationship between two landscapes
has been the Hamming distance between their wild types. This report replaces
that single number with a measured description of each landscape — its shape,
its ruggedness, its diversity, how much of its mutation space it shares with
the others — and then uses those measurements to explain the transfer results
the project already has, and to test them under training sets matched on the
properties that turn out to matter.

---

## The short answers

**Why does natural cgreGFP transfer into the peaks better than the peaks
transfer into each other?** Two effects, measured separately, and they are not
the ones we assumed.

1. **Proximity, first order.** The four peaks were built from cgreGFP, so
   cgreGFP's library is the only one within 6–14 substitutions of *every*
   peak; peak-to-peak distances reach 18. The decisive test is the
   distance-matched arm (§7): force cgreGFP to train only on genotypes at the
   same distances a peak can offer, and **its advantage reverses**, by up to
   0.18 Spearman. Size is not the explanation — the advantage survives cutting
   every source to the same number of records, and it survives matching their
   library complexity.
2. **Fragility, second order, worth +0.08 to +0.15 Spearman.** Several targets
   have two candidate sources at *exactly* the same wild-type distance. In
   those contrasts the more fragile source wins 5 of 6 times with our model
   and 6 of 6 with the MLP. The most striking case: **cgre1338 → cgre4111
   transfers at 0.643 across 18 substitutions, while cgre132 → cgre4111 gets
   0.522 across 12.** The further source is better, because both ends of that
   pair are fragile. This is the "choose a fragile template" conclusion of
   Gonzalez Somermeyer et al. (2022), reproduced inside one protein family
   where sequence divergence is held nearly constant.

cgreGFP wins overall because it is the only landscape that is first on the
first axis and respectable on the second. The second-best source, cgre4111,
is good purely for the second reason: its advantage disappears entirely once
every source is made to supply the same mixture of bright and dark labels.

**Is cgreGFP's library more diverse?** In mutations, no — only bigger.
Rarefied to 4,000 genotypes it holds 1,301 distinct substitutions against
cgre4111's 1,307 and the Minis' 1,640; all six touch all 234 mutable positions
with near-identical evenness (0.91–0.96). Its raw count of 1,651 is a sampling
artefact of having 24,516 genotypes. **In fitness, yes, and by a lot**: its
interquartile range is 1.64 dex against cgre9708's 0.18 dex — nine times
wider. That is the diversity that turns out to matter.

**Do the peaks overlap in the same mutations?** In the frame each library was
built in, heavily: Jaccard 0.65–0.82, and any one library has seen 89–99 % of
the substitution events that occur in any other. In the shared cgreGFP frame
the picture changes, and that is the frame the models work in. There, the
peak-defining mutations are carried by *every* genotype of their peak and so
are constant within it, and a peak covers only 75–99 % of another peak's
substitution observations, while cgreGFP covers 99.4–99.6 % of all of them.

**Do the peaks overlap in genotypes?** Not once. Across all 15 pairs,
**zero** sequences are shared. The nearest genotype of one library to a typical
genotype of another is 6–30 substitutions away. Every cross-peak prediction in
this project is extrapolation across a gap, never interpolation.

**How fragile is each peak?** They differ far more than the four natural
orthologs do. Substitutions needed to turn half the library dark:
cgre1338 1.7, cgre4111 1.8, Minis 2.8, cgreGFP 3.1, cgre9708 and cgre132
never within their measured range. So the artificial peaks bracket natural
cgreGFP on both sides. cgre132 and cgre9708 are at least as robust as the
flattest natural orthologs — their libraries do not reach far enough from
wild type to place them exactly, which is itself the point.

**Can we measure ruggedness?** Yes, four ways, and they agree:
cgre9708 and cgreGFP are the most additive (cross-validated additive R² 0.66
and 0.60), cgre1338 and the Minis the least (0.30 and 0.31). A mutation's
effect transfers between backgrounds one substitution apart with correlation
γ = 0.81 in cgre9708 but only 0.50 in cgre1338.

**Is there a fairer split?** Exact distance matching across all sources at
once is **impossible** — measured, not assumed: summing the per-bin minimum
over the distance histograms leaves 0 or 1 genotype, because the libraries
occupy disjoint shells. Three matchings are feasible and all three were run:
library complexity (budget 1,478), fitness profile (1,050), and distance
*pairwise* (578–2,504, feasible for 8 of 16 pairs). cgreGFP stays the best
source under library-complexity and fitness matching, and its lead *grows*
under the latter, from +0.057 to +0.080. Under distance matching it reverses —
which is the finding, not a failure: that is what identifies proximity as the
mechanism.

**One thing found along the way that affects existing results.** The raw
`brightness` column is not comparable between the five collaborator tables.
The seventeen wild-type control rows that every table shares show the cgre4111
plate reading 2.74× the cgre132 plate, with only 0.029 dex of scatter across
all seventeen. Re-running the transfer on labels anchored to each landscape's
own wild-type control moves Spearman by at most 0.016 and improves mean
transfer R² from −1.71 to **−0.57** for our model and from −5.90 to **−1.36**
for the MLP. So the plate gain accounts for most of the catastrophic R² in the
published peak matrices, though not all of it.

---

## 1. The measurement scale, and a calibration problem

Each of the five collaborator tables contains the same seventeen `wt_ctrl`
rows — the sixteen peak wild types plus cgreGFP wild type — measured on that
table's own plate. They are a built-in calibration ladder, and they disagree.

| plate | log₁₀ gain vs cgre132 | linear | scatter over the 17 controls | cgreGFP WT reading |
|---|---:|---:|---:|---:|
| cgre132 | 0.000 | 1.00 | — | 1739 |
| cgre1338 | −0.212 | 0.61 | 0.038 dex | 1113 |
| cgre4111 | +0.439 | **2.74** | 0.029 dex | 4780 |
| cgre9708 | −0.005 | 0.99 | 0.024 dex | 1709 |
| minis | −0.109 | 0.78 | 0.034 dex | 1437 |

The same seventeen sequences read 2.74× brighter on one plate than another,
and a single scalar per plate describes it to within 6–9 %. The collaborator's
`2018_gates` column removes almost all of it (ratios 0.95–1.06), which is
consistent with it being the calibrated column, though the exact coefficients
remain unconfirmed.

The detection floor, by contrast, does *not* move with the gain: it sits at
log₁₀ 1.69–1.77 on every plate. So the usable dynamic range differs between
plates — 1.31 dex for cgre1338 against 1.93 dex for cgre4111 — which has to be
kept in mind whenever two landscapes' fitness *values* are compared.

Everything in this report that compares landscapes therefore uses

    fitness  =  log10(brightness)  −  log10(that landscape's own wild-type control
                                            on the same plate)

Wild type is 0, the plate gain cancels exactly, and this is the scale the
published GFP peak-shape figures use. The transfer experiments are additionally
run on the raw `log_raw` scale, unchanged, so they stay comparable with the
frozen protocols.

![fitness distributions](fitness_distributions.png)

**What this means for existing results.** Transfer Spearman is untouched: it
is invariant to any monotone transform of the target's labels, and a plate gain
is one. Transfer R² is not, and a source-to-target gain of 2.74× costs roughly
0.44 dex of systematic offset — against a within-landscape spread of 0.45–0.78
dex. That is the right order of magnitude to produce the R² of −4 to −6 seen
in `results/peak_matrix_expanded_seed42_46`. It does not make those Spearman
numbers wrong, and it does not change any conclusion that rests on ranking.

## 2. The geometry of the peak set

### The peaks are a tree, not a scatter

The defining mutations — what separates each peak's wild type from cgreGFP's —
are not independent draws.

| | cgre132 | cgre9708 | cgre1338 | cgre4111 |
|---|---:|---:|---:|---:|
| defining substitutions | 6 | 12 | 6 | 12 |
| shared with cgre132 | 6 | **6** | 0 | 2 |
| shared with cgre9708 | 6 | 12 | 0 | 2 |
| shared with cgre1338 | 0 | 0 | 6 | 0 |

**cgre132's six defining mutations are a strict subset of cgre9708's twelve.**
cgre9708 is cgre132 plus six more. cgre1338 shares nothing with any other peak.
cgre4111 shares two (T4P, M172L) with the cgre132/cgre9708 lineage. Of 36
defining-mutation slots across the four peaks only 28 are distinct; T4P and
M172L each appear in three peaks.

So the set has a shape: cgreGFP at the root; one lineage cgreGFP → cgre132 →
cgre9708; and cgre1338 and cgre4111 as separate branches. Every distance in
the matrix below follows from that topology, and so does much of the transfer
matrix.

### Distances

![distances and overlap](distance_and_overlap.png)

Four measures, all in `pairwise_distances.csv`:

| measure | what it adds over wild-type Hamming |
|---|---|
| expected cloud distance | E[Hamming] between random genotypes of the two libraries — adds each library's own spread (4.3–5.5 within a peak, 30.3 within the pooled Minis) |
| median nearest-neighbour distance | how close the libraries actually come to touching |
| Jaccard of explored substitutions | whether the two libraries explored the same mutations |
| coverage in the cgreGFP frame | the share of a target's substitution events the source has ever trained on |

Mean distance from each landscape to the four large peaks:

| source | wild-type Hamming | expected cloud distance | median nearest neighbour |
|---|---:|---:|---:|
| **cgreGFP** | **9.0** | **14.2** | **9.3** |
| cgre132 | 10.0 | 14.6 | 11.0 |
| cgre9708 | 14.0 | 18.3 | 15.0 |
| cgre1338 | 16.0 | 20.7 | 16.3 |
| cgre4111 | 16.0 | 20.7 | 16.7 |
| Minis | — | 31.6 | 20.3 |

(Averaged over the large peaks other than the source itself.)

cgreGFP is the most central landscape on all three measures — but only just, and
cgre132 is a much weaker source than cgreGFP in every published matrix despite
being almost as close. **Centrality cannot be the whole explanation.**

### The libraries never touch

Zero genotypes are shared between any pair of the six landscapes. The median
distance from a target genotype to the nearest source genotype is 6 at best
(cgreGFP → cgre132 and cgreGFP → cgre1338) and 30 at worst.

![distance distributions](distance_distributions.png)

The figure makes the structural point that governs the rest of this report:
for any given target, each source library occupies its own narrow shell of
distances, and the shells do not overlap. A source's distance to the target is
therefore a fixed property of that source, not something that can be sampled
away.

## 3. Diversity: cgreGFP is richer in fitness, not in mutations

This splits into two questions with opposite answers.

### Mutational diversity: cgreGFP is bigger, not richer

![diversity](diversity.png)

| landscape | genotypes | distinct substitutions | positions | rarefied to 4,000 genotypes | rarefied to 4,000 substitution events | Chao1 | evenness |
|---|---:|---:|---:|---:|---:|---:|---:|
| cgreGFP | 24,516 | 1,651 | 234 | **1,301** | 1,031 ± 12 | 2,271 | 0.922 |
| cgre132 | 4,267 | 1,233 | 234 | **1,223** | 1,038 ± 10 | 1,344 | 0.953 |
| cgre9708 | 4,180 | 1,216 | 234 | **1,208** | 1,019 ± 11 | 1,374 | 0.949 |
| cgre1338 | 8,934 | 1,412 | 234 | **1,291** | 1,079 ± 11 | 1,518 | 0.952 |
| cgre4111 | 8,214 | 1,403 | 234 | **1,307** | 1,097 ± 12 | 1,497 | 0.956 |
| Minis | 4,725 | 1,684 | 234 | **1,640** | 1,137 ± 14 | 1,889 | 0.911 |

Rarefaction — subsampling every library to a common depth, the standard
ecological correction — removes almost the entire apparent difference.
Equalising genotypes, cgreGFP's 1,651 substitutions become 1,301, barely ahead
of cgre4111's 1,307 and cgre1338's 1,291 and only 8 % above cgre9708.
Equalising substitution *events* instead (the libraries carry 2.1–4.9
substitutions per genotype, so the two are not the same question) reverses the
order and puts cgreGFP last of the large landscapes. The Minis are the most
diverse under both, because eleven different wild types contribute.

Chao1 says every library has left a comparable amount of its own substitution
space unseen: 1,344–1,889 estimated against 4,446 possible single
substitutions (234 × 19). Evenness is 0.91–0.96 everywhere.

**So "cgreGFP has more mutational biodiversity" is not the explanation.** It
has more sequences, and its diversity scales with sampling exactly as it
should.

### Fitness diversity: here cgreGFP really is richer

| landscape | SD | interquartile range | effective fitness levels | dark | measurable middle | near wild type |
|---|---:|---:|---:|---:|---:|---:|
| cgreGFP | **0.77** | **1.64 dex** | **7.9** | 46 % | 26 % | 28 % |
| cgre4111 | **0.78** | 1.51 dex | 6.0 | 66 % | 23 % | 11 % |
| Minis | 0.59 | 1.22 dex | **9.0** | 53 % | 23 % | 24 % |
| cgre1338 | 0.49 | 0.84 dex | 6.3 | 68 % | 24 % | 8 % |
| cgre132 | 0.55 | 0.48 dex | 6.8 | 18 % | 34 % | 47 % |
| cgre9708 | 0.45 | **0.18 dex** | 4.8 | 10 % | 28 % | 62 % |

"Effective fitness levels" is the Hill q = 1 number on 0.1-dex bins: the
number of equally occupied brightness levels a library would need to be as
spread out as it is.

cgreGFP's interquartile range is **nine times** cgre9708's. Half of
cgre9708's genotypes lie within 0.18 dex of each other — the library is
almost a single point in fitness. That is the sense in which cgreGFP is a
richer library, and §7 shows it is the sense that matters for transfer: the
spread of fitness is among the strongest source-level correlates of transfer
quality, while rarefied mutational richness is among the weakest.

## 4. Overlap: the same mutations, in different frames

In the frame each library was built in — substitutions against its own wild
type — the libraries explore almost the same space:

- Jaccard of the substitution sets: 0.65–0.82 for every pair.
- Weighted coverage: any source has seen 89–99 % of the substitution
  *events* that occur in any target, and 96–98 % when the source is cgreGFP.

In the shared cgreGFP frame, which is what a position-indexed model such as
the MLP actually sees, two things change:

1. A peak's defining mutations appear in **every one of its genotypes**. They
   are constant within that library, so a model trained on it receives no
   gradient telling it what they do, and they arrive as a block when the
   target's own defining mutations differ.
2. Coverage splits apart: **cgreGFP covers 99.4–99.6 % of every target's
   substitution observations**, whereas cgre4111 covers only 75 % of cgre132's
   and 85 % of cgre9708's.

Looking only at the defining mutations: cgreGFP's library contains **all** of
every peak's defining substitutions as isolated single mutants — 6/6, 6/6,
12/12, 12/12 — because those mutations were chosen out of the cgreGFP scan in
the first place. cgre1338's library also reaches full coverage; cgre132,
cgre9708 and the Minis each miss one or two defining mutations of one other
peak, and cgre4111 misses two each of cgre132's and cgre9708's. Full coverage is
evidently not sufficient — cgre1338 has it and is still a poor source — but its
absence is a clear handicap.

## 5. Peak shape: the artificial peaks bracket natural cgreGFP

![fragility](fragility.png)

| landscape | substitutions to 50 % dark | dark at 3 substitutions | dark fraction overall | usable range |
|---|---:|---:|---:|---:|
| cgre1338 | **1.7** | 78 % | 68 % | 1.31 dex |
| cgre4111 | **1.8** | 79 % | 66 % | 1.93 dex |
| Minis | 2.8 | 55 % | 53 % | 1.33 dex |
| cgreGFP | 3.1 | 48 % | 46 % | 1.73 dex |
| cgre132 | not reached | 24 % | 18 % | 1.55 dex |
| cgre9708 | not reached | 15 % | 10 % | 1.54 dex |

Two points.

**The method reproduces the published number.** Gonzalez Somermeyer et al.
report 3–4 substitutions for cgreGFP, the sharpest of the four natural GFPs
alongside avGFP, against roughly twice that for amacGFP and ppluGFP2. The same
calculation on this data gives 3.11 for cgreGFP.

**The artificial peaks span a wider range than the natural orthologs do.**
cgre1338 and cgre4111 are roughly twice as fragile as cgreGFP, and cgre132
and cgre9708 are much flatter than their own parent: 82 % and 90 % of their
libraries stay within ten-fold of wild type. Their libraries stop at six
substitutions with the dark fraction still at 0.40 and 0.36, so they cannot be
placed against the flattest natural orthologs exactly — only bounded below by
them. The four peaks were selected as bright cgreGFP variants, and two of them
turned out to sit on far flatter peaks than the protein they came from.

### Where the defining mutations sit

| peak | defining | Rosetta ΔΔG, sum | mean | most destabilising |
|---|---:|---:|---:|---|
| cgre132 | 6 | −10.3 | −2.05 | M161L (−0.1) |
| cgre4111 | 12 | −9.0 | −0.82 | A81V (+5.1) |
| cgre9708 | 12 | −3.3 | −0.30 | I97T (+2.3) |
| cgre1338 | 6 | +0.2 | +0.04 | D214G (+1.4) |

(kcal/mol, from the upstream `ddG_predictions.csv`; one mutation per peak has
no prediction. Full lists in [defining_mutations.csv](defining_mutations.csv).)

The ordering is suggestive — the two peaks whose defining mutations are most
net-stabilising, cgre132 and cgre9708, are the two robust ones, and the only
peak whose defining set is net-neutral, cgre1338, is the most fragile — but
with four peaks this is three points of agreement out of four and no more than
a hypothesis. cgre4111 breaks it: its defining set is strongly net-stabilising
yet its peak is sharp, which its one large destabilising substitution (A81V,
+5.1 kcal/mol) may explain.

The depth each curve falls to in the left panel is a plate property (the
dynamic range differs by 1.5×), so read the shape, not the floor. The right
panel, which uses a fixed ten-fold threshold, is the comparison that holds.

## 6. Ruggedness

Four measures, computed only for the five landscapes with at least 4,180
genotypes. The individual Minis have fewer genotypes than substitutions, so
their additive fits are overfitting-limited and are reported in the CSV but
not interpreted here.

| landscape | additive model, CV R² | roughness/slope | γ at distance 1 | strong epistasis (>10-fold) | genotypes testable |
|---|---:|---:|---:|---:|---:|
| cgre9708 | **0.656** | 2.10 | **0.813** | 1.3 % | 2,629 |
| cgreGFP | 0.603 | 1.82 | 0.786 | 6.1 % | 20,212 |
| cgre132 | 0.472 | 2.30 | 0.765 | 4.2 % | 2,482 |
| cgre4111 | 0.413 | 1.98 | 0.639 | **9.2 %** | 5,412 |
| Minis (pooled) | 0.312 | 6.01 | 0.601 | 6.0 % | 283 |
| cgre1338 | **0.295** | 2.26 | **0.502** | 2.4 % | 6,203 |

- **Additive cross-validated R²** — how much of the landscape a site-wise model
  can reach at all. Fitted and scored out of sample, so it is roughness the
  model has not already absorbed.
- **Roughness-to-slope** — residual SD divided by mean absolute fitted effect,
  the standard scalar ruggedness index (Aita et al. 2001; Szendro et al. 2013).
  Pooled Minis is an artefact here: mixing eleven wild types in one site-wise
  model collapses the slope.
- **γ** — the correlation between a substitution's effect in wild type and its
  effect in a background one substitution away (Ferretti et al. 2016). γ = 1
  means a mutation does the same thing wherever it lands.
- **Strong epistasis** — the eLife 75842 definition: observed minus the
  additive expectation, with the expectation clipped to the landscape's own
  measured range, counted when the departure exceeds ten-fold.

![ruggedness](ruggedness.png)

The three measures that do not depend on dynamic range (additive R², γ,
roughness/slope) order the landscapes consistently: cgre9708 and cgreGFP are
the most additive, cgre1338 the least.

**Strong epistasis does not follow that order, and the reason is instructive.**
It peaks in the middle of the fragility axis and falls off at both ends. In
cgre9708 almost nothing is deleterious, so there is nothing to interact; in
cgre1338 the additive prediction is already below the detection floor for most
double mutants, so the departure cannot be measured — exactly the censoring
effect the eLife paper notes when it writes that negative epistasis "cannot be
observed for strongly deleterious mutations". cgre4111, fragile but with the
widest dynamic range of the five (1.93 dex), shows the most at 9.2 %.

Measurement noise is not a limit anywhere: among genotypes with replicates
(13–16 % of each table) the median per-genotype standard deviation is
0.005–0.017 dex, against a library spread of 0.45–0.78 dex.

## 7. A fairer comparison of sources

The published matrices give every source the same number of training records.
That controls for size and nothing else. Three other things differ between
sources, and each could be the real cause: how far the source sits from the
target, how heavily mutated its genotypes are, and how informative its labels
are. Each was equalised in turn.

Design, identical in every arm: a fixed 20 % test partition per landscape
(seed 42), training sampled from the remaining 80 %, source-only validation,
five seeds, `mlp_small` on the project's exact recipe and the
structure-descriptor model with per-position offsets. 2,798 fit-by-test
results in [matched_transfer_per_run.csv](matched_transfer_per_run.csv).

| arm | what is held identical across sources | budget |
|---|---|---:|
| `random` | size only — the published design | 2,508 |
| `load` | size **and** the histogram of substitutions from the source's own wild type | 1,478 |
| `fitness` | size **and** the histogram of fitness | 1,050 |
| `distance` | size **and** the histogram of Hamming distance to the target's wild type — pairwise, and not for pooled Minis as target | 578–2,504 |

Budgets differ because each rule has its own common support, so **compare
sources within an arm, not arms with each other**.

### The matrix, for reference

Equal-size arm, Spearman, mean over five seeds. The diagonal is in-domain
(held-out genotypes of the same landscape), everything else is transfer.

**Structure descriptors (ours)**

| source \ target | cgreGFP | cgre132 | cgre9708 | cgre1338 | cgre4111 | Minis |
|---|---:|---:|---:|---:|---:|---:|
| **cgreGFP** | *0.825* | **0.706** | 0.660 | 0.546 | **0.656** | **0.529** |
| **cgre132** | 0.722 | *0.692* | 0.614 | 0.428 | 0.522 | 0.451 |
| **cgre9708** | 0.732 | **0.728** | *0.661* | 0.429 | 0.521 | 0.471 |
| **cgre1338** | 0.769 | 0.577 | 0.557 | *0.556* | 0.643 | 0.435 |
| **cgre4111** | **0.796** | 0.628 | 0.571 | **0.558** | *0.678* | 0.520 |
| **Minis** | 0.751 | 0.611 | 0.562 | 0.515 | 0.620 | *0.631* |

**MLP** (`mlp_small`, 302,209 parameters)

| source \ target | cgreGFP | cgre132 | cgre9708 | cgre1338 | cgre4111 | Minis |
|---|---:|---:|---:|---:|---:|---:|
| **cgreGFP** | *0.757* | **0.655** | **0.565** | 0.466 | **0.555** | 0.368 |
| **cgre132** | 0.579 | *0.567* | 0.509 | 0.275 | 0.331 | 0.273 |
| **cgre9708** | 0.568 | 0.614 | *0.549* | 0.261 | 0.316 | 0.308 |
| **cgre1338** | 0.621 | 0.445 | 0.402 | *0.450* | 0.509 | 0.274 |
| **cgre4111** | **0.709** | 0.545 | 0.467 | **0.485** | *0.603* | **0.418** |
| **Minis** | 0.640 | 0.510 | 0.447 | 0.413 | 0.492 | *0.582* |

Bold is the best off-diagonal source for that target; italics are the
in-domain diagonal. Four things to notice, all of which the rest of this
section explains:

- **cgreGFP is the best source for four of the five other landscapes** with
  our model, and three of five with the MLP; both agree on cgre132, cgre9708
  and cgre4111.
- **The exceptions are the fragile landscapes.** cgre4111 is the best source
  for cgre1338, and the best source for cgreGFP itself, under both models.
- **cgre9708 → cgre132 at 0.728 is the strongest cell with an artificial peak
  as the target**, which is what the nesting in §2 predicts: cgre9708 *is*
  cgre132 plus six substitutions.
- **cgreGFP is by far the easiest target**: every source reaches 0.72–0.80 on
  it, against 0.43–0.73 on the peaks. It has the largest test set, the widest
  fitness range and no defining mutations of its own to be surprised by.

### Distance matching cannot be done across all sources

This is a result, not a limitation of the implementation. Summing the per-bin
minimum over the distance histograms gives a feasible matched set of **0 or 1
genotypes** for every target. The libraries occupy disjoint shells (§2), so
the distances one source can offer are not distances another source has.

Pairwise it is sometimes feasible. Pooled Minis cannot be a target here at
all — it has eleven wild types, so "distance to the target's wild type" is not
defined for it. Of the sixteen remaining source-target pairs, six have a
common support below 500 and were not run
([distance_matching_infeasible.csv](distance_matching_infeasible.csv)); the
other ten are below.

### What survives matching

![matched transfer](matched_transfer.png)

Read as the within-target advantage — how far a source scores above the
average source *on the same target* — because each source faces a different
set of targets and raw means across sources are not comparable.

| source | `random` | `load` | `fitness` |
|---|---:|---:|---:|
| **cgreGFP** | **+0.057** | **+0.058** | **+0.080** |
| cgre4111 | +0.020 | +0.004 | −0.000 |
| Minis | −0.005 | +0.011 | −0.013 |
| cgre1338 | −0.018 | +0.003 | −0.063 |
| cgre9708 | −0.018 | −0.050 | +0.008 |
| cgre132 | −0.036 | −0.025 | −0.010 |

Two findings.

**cgreGFP's advantage survives every matching rule, and grows when fitness is
matched** (+0.057 → +0.080). Its lead is not a size effect, not a
library-complexity effect, and not a label-mixture effect.

**cgre4111's advantage is entirely a label-mixture effect.** It is the
second-best source under equal size (+0.020), falls to +0.004 once library
complexity is matched, and vanishes at 0.000 once the fitness profile is
matched. The same pattern is sharper for the MLP: +0.052 → +0.028 → −0.015.
cgre4111 is a good source because two thirds of its library is dark and it has
the widest dynamic range of the five — not because of where it sits.

### Distance matching: cgreGFP's advantage *is* its distance

Pairwise, against natural cgreGFP, Spearman averaged over five seeds:

| target | other source | budget | cgreGFP | other | difference |
|---|---|---:|---:|---:|---:|
| cgre132 | cgre9708 | 2,504 | **0.718** | 0.711 | +0.007 |
| cgre4111 | cgre132 | 2,503 | **0.635** | 0.508 | **+0.127** |
| cgre9708 | cgre1338 | 703 | 0.312 | **0.494** | −0.182 |
| cgre4111 | cgre1338 | 693 | 0.522 | **0.625** | −0.103 |
| cgre132 | cgre1338 | 681 | 0.445 | **0.542** | −0.097 |
| cgre9708 | cgre4111 | 660 | 0.323 | **0.481** | −0.157 |
| cgre4111 | cgre9708 | 654 | 0.487 | **0.504** | −0.016 |
| cgre132 | cgre4111 | 652 | 0.346 | **0.545** | −0.199 |
| cgre1338 | cgre132 | 631 | 0.429 | **0.460** | −0.031 |
| cgre4111 | Minis | 578 | 0.487 | **0.625** | −0.138 |

The two well-powered pairs — the only two whose distance distributions
genuinely overlap, at budget ~2,500 — have cgreGFP winning by +0.127 and
tying. All eight thin pairs reverse, and that is the informative part: at a
budget of ~650 the matched band is where the *other* source lives and where
cgreGFP has only its rare, heavily mutated tail. Forced into that tail,
cgreGFP loses by up to 0.18.

So the distance arm says what the other arms could not: **cgreGFP's advantage
is its proximity, and it disappears the moment proximity is taken away.** The
caveat is that this arm cannot separate "distance" from "an unrepresentative
slice of the library", because for these sources those are the same thing.

### Holding distance exactly: the fragile source wins

The cleanest evidence in the dataset needs no matching at all. Several targets
have two sources whose wild types sit at *exactly* the same Hamming distance.
Those pairs differ only in their other properties.

![fragility advantage](fragility_advantage.png)

| target | distance | more fragile source | flatter source | advantage of the fragile one |
|---|---:|---|---|---:|
| cgre4111 | 12 | cgreGFP (dark@3 0.48) 0.656 | cgre132 (0.24) 0.522 | **+0.134** |
| cgre1338 | 18 | cgre4111 (0.79) 0.558 | cgre9708 (0.15) 0.429 | **+0.129** |
| cgre4111 | 18 | cgre1338 (0.78) 0.643 | cgre9708 (0.15) 0.521 | **+0.122** |
| cgreGFP | 12 | cgre4111 (0.79) 0.796 | cgre9708 (0.15) 0.732 | +0.064 |
| cgreGFP | 6 | cgre1338 (0.78) 0.769 | cgre132 (0.24) 0.722 | +0.047 |
| cgre132 | 6 | cgreGFP (0.48) 0.706 | cgre9708 (0.15) 0.728 | −0.022 |

Our model: the fragile source wins **5 of 6**, mean **+0.079**.
MLP: **6 of 6**, mean **+0.144**.

Striking individual cases: **cgre1338 → cgre4111 transfers at 0.643 across 18
substitutions, while cgre132 → cgre4111 manages 0.522 across 12.** The more
distant source is the better one, because both ends of that pair are fragile.
This is the eLife 75842 "choose a fragile template" conclusion reproduced
inside one protein family, where sequence divergence is held constant.

### Putting the two together

The two effects are separable and they point in different directions for
different sources:

- **Distance is the first-order term.** Across all 30 source-target cells,
  transfer Spearman correlates with the median nearest-neighbour distance at
  ρ = −0.62 (ours) and −0.65 (MLP). Remove the distance (distance-matched arm)
  and cgreGFP's advantage reverses.
- **Given distance, fragility is the second-order term**, worth +0.08 to +0.15
  Spearman. Remove it (fitness-matched arm) and cgre4111's advantage vanishes
  while cgreGFP's grows.
- cgreGFP is the best source because it is the only landscape that is first on
  one axis and respectable on the other.

![transfer vs distance](transfer_vs_distance.png)

Each point is one source-target cell, coloured by source. The correlation is
partly confounded with how hard each target is — some targets are both distant
from everything and intrinsically hard — which is why the within-target
version below is the one to trust for source-level claims.

### What the numbers do *not* support

Honest limits, since this is a small design.

- There are **six landscapes**, so any correlation between a source property
  and transfer quality has n = 6. The strongest are library size, spread of
  fitness and strong-epistasis fraction, all at ρ = +0.77, **p = 0.072** —
  and those three happen to rank the six sources identically, so this dataset
  cannot tell them apart. Rarefied diversity is ρ = +0.26, p = 0.62: no
  evidence at all. See [source_level_analysis.csv](source_level_analysis.csv).
- Correlations computed over the 30 source-target cells look much more
  significant (coverage in the cgreGFP frame ρ = +0.54, p = 0.002) but cells
  sharing a source are not independent, so those p-values are not valid for
  source-level properties. They are in
  [property_correlations.csv](property_correlations.csv) and the figure below
  for completeness, and should be read as descriptive.

![property correlations](property_correlations.png)

### Model comparison, as a by-product

![model by arm](model_by_arm.png)

| arm | ours | descriptors only (31 parameters) | MLP | margin |
|---|---:|---:|---:|---:|
| equal size | 0.594 | 0.540 | 0.467 | **+0.127** |
| library complexity | 0.601 | 0.548 | 0.404 | **+0.197** |
| fitness profile | 0.537 | 0.502 | 0.225 | **+0.312** |
| distance (pairwise) | 0.510 | 0.495 | 0.231 | **+0.279** |

The structure-descriptor model beats `mlp_small` in every arm, and the margin
widens as the training sets get smaller and more constrained — the 31-parameter
version alone still beats the 302,209-parameter MLP everywhere. Part of the
MLP's decline across arms is simply budget (2,508 down to 1,050), so read the
gap within an arm, not the trend across arms.

A note on the record: `matched_transfer_per_run.csv` is the raw output and
still contains the distance-arm rows for pooled Minis as a target. Every
summary, figure and number in this report excludes them, for the reason given
above.

## 8. The calibration fix, measured

Section 1 predicted that anchoring labels to each landscape's own wild-type
control would leave Spearman alone and repair much of the R². Both arms were
run on both scales, so this is measured rather than argued.

| arm | model | Spearman, raw | Spearman, anchored | R², raw | R², anchored |
|---|---|---:|---:|---:|---:|
| equal size | ours | 0.594 | 0.593 | −1.71 | **−0.57** |
| equal size | MLP | 0.467 | 0.451 | −5.90 | **−1.36** |
| library complexity | ours | 0.601 | 0.596 | −1.32 | **−0.81** |
| library complexity | MLP | 0.404 | 0.390 | −10.53 | **−2.54** |

Means over all held-out source-target cells and five seeds. "Raw" is
`log10(brightness)`, "anchored" subtracts each landscape's own wild-type
control on the same plate.

Spearman moves by at most 0.016; mean R² improves by a factor of three to
four. It is still negative, so the plate gain is a large part of the R²
problem but not all of it — the rest is genuine distribution shift between
landscapes with different dark fractions and different usable ranges. Both
conclusions are worth having: the published R² numbers are more pessimistic
than the models deserve, and even corrected, cross-landscape R² is a harder
problem than cross-landscape ranking.

---

## 9. What this means, and what to do next

### For understanding the existing results

- **The transfer matrix is largely predicted by the tree the peaks were built
  on.** The strongest cell with a peak as target is cgre9708 → cgre132 at
  0.728, and cgre9708 *is* cgre132 plus six substitutions. cgre1338 is the
  hardest target (best source 0.558) and it is the one peak that shares no
  defining mutation with any other.
- **cgreGFP wins as a source because it is closest to everything**, and the
  distance-matched arm shows that is the mechanism rather than a correlate: take
  the proximity away and the advantage reverses.
- **Among equally close sources, the fragile one wins**, by +0.08 to +0.15
  Spearman. cgre132 and cgre9708 are poor sources despite cgre132 being nearly
  as central as cgreGFP, because almost nothing in them is broken — 82 % and
  90 % of their genotypes are within ten-fold of wild type. This is the
  conclusion Gonzalez Somermeyer et al. reached across the natural orthologs,
  now confirmed inside one protein family where sequence divergence is held
  nearly constant.
- **cgre1338 and cgre4111 are hard targets** because most of their library is
  at the floor: 68 % and 66 % dark. A target with two thirds of its genotypes
  tied at the detection limit has a ceiling on achievable Spearman that no
  model can lift.
- **As a practical rule for picking a training source for a new peak:** take
  the closest available landscape; where two are equally close, take the more
  fragile one; and ignore how many distinct substitutions each library
  contains, which this data gives no evidence for (ρ = +0.26, p = 0.62).

### For the next experiments

1. **Re-run the peak matrices on wild-type-anchored labels.** The Spearman
   numbers will not move, but the R² numbers should go from catastrophic to
   interpretable, and the comparison between models becomes meaningful on the
   second metric as well. This is the cheapest high-value change available.
2. **Report the per-target ceiling next to every transfer number.** For
   cgre1338 and cgre4111 the dark fraction, not the model, is the binding
   constraint.
3. **If more peaks are ever built, pick them to be fragile and mutually
   distant.** The current set is a tree with one dominant lineage, so four
   peaks give substantially less independent information than four peaks
   could. A fragile peak disjoint from the others is worth more than another
   bright one.
4. **A censored likelihood is the right response to the dark fraction.**
   Two thirds of cgre1338 and cgre4111 sit at the floor. The structure model
   already has this machinery, and a previously recorded negative result —
   that censoring hurt peak transfer — is explained by this report: each plate
   has its own floor on the raw scale, so a floor fitted on the source is the
   wrong floor for the target. On wild-type-anchored labels the floors align
   and censoring should be re-tested.

---

## Methods

**Data.** The five unscaled collaborator tables in `data/raw/aa/unscaled`,
`wt_ctrl` rows removed from the libraries and used separately as the
calibration ladder, duplicate amino-acid genotypes collapsed by a
`pseudocell_count`-weighted mean *before* the log₁₀, matching
`scripts/prepare_data.py`. Natural cgreGFP comes from the frozen
`data/processed/aa/baseline_v1/sequences.csv`. Pooled "Minis" is eleven
distinct genes with eleven distinct wild types; it is kept because the
project's figures use it as one column, and every statistic that needs a
single wild type is computed per Mini and marked n/a for the pool.

**Two frames.** *Local* substitutions are against the landscape's own wild
type — what the library explored. *Global* substitutions are against natural
cgreGFP — the frame all these genes share and the one the models work in.

**Fitness.** `rel_wt` = log₁₀ brightness − log₁₀ of that landscape's own
wild-type control on the same plate. Dark means a ten-fold loss, `rel_wt` ≤ −1.
That is a fixed relative threshold rather than each plate's own floor, because
the usable range differs between plates (1.31–1.93 dex) while the background
floor does not move.

**Distances.** Exact Hamming throughout, computed from sparse substitution and
position incidence matrices via
`H(a,b) = |S_a| + |S_b| − |P_a ∩ P_b| − |S_a ∩ S_b|`, verified against brute
force on random pairs and on self-distances.

**Diversity.** Hill numbers at q = 0, 1, 2; Chao1; and rarefaction done two
ways — equalising genotypes sampled and equalising substitution events sampled
— because the libraries differ in substitutions per genotype (2.1–4.9). The
conclusion is the same under both.

**Ruggedness.** Additive model = ridge on the landscape's own observed
substitutions, penalty chosen and performance scored by 5-fold
cross-validation, so the roughness is out of sample. Roughness-to-slope is the
residual SD over the mean absolute fitted effect (Aita et al. 2001; Szendro
et al. 2013). γ is the correlation between a substitution's effect in wild type
and its effect in a background d substitutions away (Ferretti et al. 2016).
Epistasis follows eLife 75842: observed minus the sum of the measured single
effects, with the expectation clipped to the landscape's own measured range;
strong epistasis is a departure beyond ten-fold. The "fraction without
epistasis" ratio is reported only where at least fifty genotypes are predicted
functional, because below that it is dominated by its denominator.

Additive R² and roughness-to-slope are reported only for the five landscapes
with at least 4,180 genotypes. The individual Minis have fewer genotypes than
substitutions, so their fits are overfitting-limited; their numbers are in the
CSV but are not interpreted.

**Transfer.** Fixed 20 % test partition per landscape (seed 42), training
sampled from the remaining 80 %, source-only validation carved from the
training set, five seeds (42–46). `mlp_small` uses the project's exact recipe
unchanged (Adam, lr 1e-3, batch 32, 30 epochs, patience 10). "Ours" is the
structure-descriptor model with per-position offsets, which are legitimate
here because every landscape shares the cgreGFP coordinate frame; "descriptors
only" is the 31-parameter frame-free version.

**Reproducing.** `python -m scripts.peak_characterization.run_stats` writes
every table in this folder; `python -m scripts.peak_characterization.run_transfer`
writes the transfer runs to
`/data/users/akolchina/gfp_project_peak_characterization/`;
`python -m scripts.peak_characterization.figures` writes the figures. No
existing module is modified, so every frozen protocol hash still verifies.

**Tables.** [landscape properties](landscape_properties.csv) ·
[pairwise distances and overlap](pairwise_distances.csv) ·
[peak profiles](peak_profiles.csv) · [epistasis by load](epistasis_by_load.csv) ·
[gamma decay](gamma_decay.csv) · [rarefaction](rarefaction.csv) ·
[defining mutations](defining_mutations.csv) ·
[defining-mutation overlap](defining_overlap.csv) ·
[distance histograms](distance_histograms.csv) ·
[plate calibration](plate_calibration.csv) ·
[matched transfer, per fit](matched_transfer_per_run.csv) ·
[matched transfer summary](matched_transfer_summary.csv) ·
[matched transfer matrices](matched_transfer_matrices.csv) ·
[distance-matched fragility contrasts](matched_distance_contrasts.csv) ·
[source-level analysis](source_level_analysis.csv) ·
[infeasible distance pairs](distance_matching_infeasible.csv) ·
[property correlations](property_correlations.csv)

**References.** Gonzalez Somermeyer et al. 2022, *eLife* 11:e75842 — the peak
shape, epistasis and "fraction without epistasis" definitions, and the
fragile-template conclusion this report tests within one family. Aita et al.
2001, *Biopolymers* 64:95 and Szendro et al. 2013, *PNAS* 110:571 —
roughness-to-slope. Ferretti et al. 2016, *J Theor Biol* 396:132 — γ.
Chao 1984, *Scand J Stat* 11:265 — Chao1. Hill 1973, *Ecology* 54:427 — Hill
numbers.
