# Why cgreGFP is a better training source than another peak

**[Interactive version](https://claude.ai/artifact/24t9hP8zcKnw4T7GcRWBxJ)** ·
[local copy](peak_explorer.html) · [long version with all the caveats](DETAILS.md)

## The answer

Two things decide transfer, and cgreGFP is the only landscape that has both.

1. **It is closest to everything.** All four peaks were built out of cgreGFP, so it sits
   6–12 substitutions from each of them. The peaks sit 12–18 from each other.
2. **Enough of it is broken.** A library teaches a model what kills fluorescence only if
   some of its variants are dead. cgreGFP is 46 % dark; cgre9708 is 10 % dark and so
   teaches almost nothing.

## Every explanation, tested

Each property was held equal across all sources and the transfer re-run. If cgreGFP's
lead survives, that property was not the cause.

| | explanation | the test | result |
|---|---|---|---|
| ✓ | **distance to the target** | match it, so cgreGFP must train on its far tail | **lead reverses, −0.18** |
| ✓ | **fragility of the source** | compare two sources at the identical distance | **fragile wins 5/6, +0.079** |
| ✗ | library size | cut every source to 2,508 records | lead survives, +0.057 |
| ✗ | library complexity | same mutations per variant in every source | lead survives, +0.058 |
| ✗ | mutational diversity | count substitutions at equal sampling depth | cgreGFP is not the richest |
| ✗ | bright/dark label mixture | identical fitness histogram in every source | lead **grows**, +0.080 |

"Lead" = how far cgreGFP scores above the average source on the same target, over five
held-out targets and five seeds.

## Proof 1 — distance is doing the work

Mean substitutions from each source to the other large peaks:

| cgreGFP | cgre132 | cgre9708 | cgre1338 | cgre4111 |
|---:|---:|---:|---:|---:|
| **9.0** | 10.0 | 14.0 | 16.0 | 16.0 |

cgreGFP is the most central — but cgre132 is nearly as central and is a much weaker
source, so centrality by itself proves nothing. The proof is what happens when the
distance advantage is removed. Train each source only on variants that sit at the same
distances from the target, at the same budget:

| target | rival | records | cgreGFP | rival | difference |
|---|---|---:|---:|---:|---:|
| cgre132 | cgre9708 | 2,504 | **0.718** | 0.711 | +0.007 |
| cgre4111 | cgre132 | 2,503 | **0.635** | 0.508 | +0.127 |
| cgre9708 | cgre1338 | 703 | 0.312 | **0.494** | −0.182 |
| cgre4111 | cgre1338 | 693 | 0.522 | **0.625** | −0.103 |
| cgre132 | cgre1338 | 681 | 0.445 | **0.542** | −0.097 |
| cgre9708 | cgre4111 | 660 | 0.323 | **0.481** | −0.157 |
| cgre4111 | cgre9708 | 654 | 0.487 | **0.504** | −0.016 |
| cgre132 | cgre4111 | 652 | 0.346 | **0.545** | −0.199 |
| cgre1338 | cgre132 | 631 | 0.429 | **0.460** | −0.031 |
| cgre4111 | Minis | 578 | 0.487 | **0.625** | −0.138 |

**cgreGFP loses 8 of 10.** The two it does not lose are the only pairs whose distance
distributions genuinely overlap, so a full budget was available; in the other eight the
matched band is where the rival lives and cgreGFP has only its rare, heavily mutated
tail. Matching distance across all five sources at once is impossible — the per-bin
minima sum to 0 or 1 genotype, because each library occupies its own disjoint shell.

![distance distributions](distance_distributions.png)

## Proof 2 — among equally close sources, the broken one teaches more

Six cases where two sources sit at **exactly** the same Hamming distance from the same
target. Distance is held fixed by the data itself.

| target | distance | more fragile source | flatter source | advantage |
|---|---:|---|---|---:|
| cgre4111 | 12 | cgreGFP (48 % dark) 0.656 | cgre132 (24 %) 0.522 | **+0.134** |
| cgre1338 | 18 | cgre4111 (79 %) 0.558 | cgre9708 (15 %) 0.429 | **+0.129** |
| cgre4111 | 18 | cgre1338 (78 %) 0.643 | cgre9708 (15 %) 0.521 | **+0.122** |
| cgreGFP | 12 | cgre4111 (79 %) 0.796 | cgre9708 (15 %) 0.732 | +0.064 |
| cgreGFP | 6 | cgre1338 (78 %) 0.769 | cgre132 (24 %) 0.722 | +0.047 |
| cgre132 | 6 | cgreGFP (48 %) 0.706 | cgre9708 (15 %) 0.728 | −0.022 |

Our model: fragile wins **5 of 6**, mean **+0.079**. MLP: **6 of 6**, mean **+0.144**.

The clearest single case: **cgre1338 → cgre4111 reaches 0.643 across 18 substitutions
while cgre132 → cgre4111 manages 0.522 across 12.** The *further* source wins, because
both ends of that pair are fragile.

![fragility advantage](fragility_advantage.png)

How much of each library is broken, and how fast it breaks:

| | cgre9708 | cgre132 | cgreGFP | Minis | cgre4111 | cgre1338 |
|---|---:|---:|---:|---:|---:|---:|
| fraction dark | 10 % | 18 % | 46 % | 53 % | 66 % | 68 % |
| substitutions to 50 % dark | not reached | not reached | 3.1 | 2.8 | 1.8 | 1.7 |

cgre132 and cgre9708 were picked as bright variants and turned out to sit on much
flatter peaks than their parent. That is why they are poor teachers despite being well
placed. (3.1 for cgreGFP reproduces the 3–4 reported in eLife 75842.)

![fragility](fragility.png)

## Proof 3 — what it is not

| | the number that kills it |
|---|---|
| **Not size.** cgreGFP has 24,516 variants against 4,180–8,934. | Cut to 2,508 each: lead unchanged at **+0.057** |
| **Not diversity.** | At equal depth cgreGFP holds **1,301** distinct substitutions against cgre4111's **1,307** and the Minis' **1,640** |
| **Not label mixture.** | Identical fitness histogram in every source: lead **grows** to **+0.080** |

All six libraries touch all 234 mutable positions, with evenness 0.91–0.96. cgreGFP's
raw count of 1,651 substitutions is purely its larger sample.

![diversity](diversity.png)

## The result this explains

Spearman, equal-size training, five seeds. Rows are the source, columns the held-out
target; the diagonal is in-domain.

| source \ target | cgreGFP | cgre132 | cgre9708 | cgre1338 | cgre4111 | Minis |
|---|---:|---:|---:|---:|---:|---:|
| **cgreGFP** | *0.825* | **0.706** | **0.660** | 0.546 | **0.656** | **0.529** |
| **cgre132** | 0.722 | *0.692* | 0.614 | 0.428 | 0.522 | 0.451 |
| **cgre9708** | 0.732 | **0.728** | *0.661* | 0.429 | 0.521 | 0.471 |
| **cgre1338** | 0.769 | 0.577 | 0.557 | *0.556* | 0.643 | 0.435 |
| **cgre4111** | **0.796** | 0.628 | 0.571 | **0.558** | *0.678* | 0.520 |
| **Minis** | 0.751 | 0.611 | 0.562 | 0.515 | 0.620 | *0.631* |

cgreGFP is the best source for four of the five others. The two exceptions are the
fragile landscapes, where cgre4111 wins — reason 2 beating reason 1. The strongest cell
with a peak as target, cgre9708 → cgre132 at 0.728, is the one pair where **cgre9708's
twelve defining mutations contain cgre132's six exactly**: the peaks are a tree, not a
scatter, and cgre1338 shares no defining mutation with anything.

No two libraries share a single genotype. Every cross-peak prediction is extrapolation
across a gap of at least six substitutions.

## One more thing, found on the way

The raw `brightness` column is **not comparable between the five collaborator tables**.
All five contain the same seventeen wild-type control rows, and those read **2.74×
brighter** on the cgre4111 plate than on the cgre132 plate, with 0.029 dex of scatter.

Anchoring every label to its own landscape's wild-type control leaves Spearman unchanged
(≤ 0.016) and takes mean transfer R² from −1.71 to **−0.57** for our model and −5.90 to
**−1.36** for the MLP. Most of the catastrophic R² in the published peak matrices is this
plate gain, not the models.

## What to do next

1. **Re-run the peak matrices on wild-type-anchored labels.** Spearman will not move;
   R² becomes interpretable. Cheapest high-value change available.
2. **Pick a training source by distance first, fragility second.** Ignore how many
   distinct substitutions a library has — this data gives no evidence for it.
3. **Report the per-target ceiling.** cgre1338 and cgre4111 are 68 % and 66 % dark; the
   dark fraction, not the model, is the binding constraint there.
4. **Re-test censoring on anchored labels.** The earlier negative result is explained:
   each plate has its own floor on the raw scale, so a source-fitted floor is the wrong
   floor for the target.
5. **If more peaks are built, make them fragile and mutually distant.** The current set
   is one dominant lineage, so four peaks carry less independent information than four
   peaks could.

## Honest limits

- Six landscapes, so any source-property correlation has **n = 6**. Library size, spread
  of fitness and strong-epistasis fraction rank the sources identically at ρ = +0.77,
  **p = 0.072** — this data cannot separate them. Rarefied diversity: ρ = +0.26, p = 0.62.
- The distance-matched arm cannot separate "distance" from "an unrepresentative slice of
  the library", because for these sources those are the same thing.
- Eight of sixteen distance pairs had too little common support to run.

Methods, all tables, the ruggedness measures, the γ decay and the full caveats are in
**[DETAILS.md](DETAILS.md)**.

[landscape properties](landscape_properties.csv) ·
[pairwise distances](pairwise_distances.csv) ·
[matched transfer](matched_transfer_summary.csv) ·
[distance contrasts](matched_distance_contrasts.csv) ·
[plate calibration](plate_calibration.csv)
