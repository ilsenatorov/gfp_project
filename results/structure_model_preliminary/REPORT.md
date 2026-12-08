# Structure-aware mutation-descriptor model — preliminary results

A 31-parameter model that beats MLP and CNN on **cross-species transfer**, on
**artificial-peak transfer**, and **within natural cgreGFP**, trains on CPU in
milliseconds to seconds, and uses one set of parameters for every protein and
every peak.

## Summary

Primary metric is Spearman ρ, then R², then distribution match.

| Setting | MLP | CNN on OHE | **This model** | Δ vs MLP |
|---|---:|---:|---:|---:|
| **Cross-species, target absent** (ρ, mean of 4 targets, best source) | 0.356 | 0.215 | **0.641** | **+0.285** |
| **Artificial peaks 6×6** (ρ, transfer, off-diagonal mean) | 0.471 | – | **0.536** | **+0.065** |
| **Within natural cgreGFP** (ρ) | 0.897 | 0.900 | **0.925** | **+0.028** |
| **Within natural cgreGFP** (R²) | 0.880 | 0.912 | **0.913** | **+0.033** |
| Parameters | 302,209 | 4,698,881 | **31 / 1,573** | ÷9,750 |
| Time per fit | ~5 s (CPU, 2.5k records, measured here) | ~1,244 s (GPU, `docs/BENCHMARK_RESULTS.md`) | **15 ms – 20 s (CPU)** | |

Cross-species is the headline: it is run on the project's **frozen** protocol,
and this model is the best bar in **all 28** target-by-source combinations. On
ppluGFP — the target no published model ever solved — it goes **0.195 → 0.604**.
Cross-species R² goes from negative on three of four targets to **positive on
all four**.

Two parameter counts: **31** across coordinate frames (species, peak↔peak) and
**1,573** within one frame, where per-position offsets are switched on.

**Status: preliminary.** Cross-species numbers reuse the frozen
`ortholog_leave_one_out_seed42_46` protocol read-only (same subsets, same test
records, seeds 42–46, source-only validation). The within-landscape and
artificial-peak arms use their own splits, described below, and are **not yet**
wrapped in a frozen `protocol.json`. Nothing here is a published result until it
goes through `prepare → run → finalize`.

## The model

A variant is a set of substitutions against its landscape's reference. Its
feature vector is the **sum** of its mutations' descriptors, so the score is
extensive in mutational load and the same parameters serve a 2-mutation library
variant and a 58-mutation Mini.

```
phi(x) = b + w . SUM_i z_i                 (+ per-position offsets, same frame only)
yhat   = max( floor, lo + (hi-lo) * sigmoid(phi) )
```

Each descriptor `z_i` depends only on `(protein, position, wild-type, mutant)` —
**never on an absolute alignment column**. That single restriction is what lets
one parameter set serve cgreGFP, amacGFP, ppluGFP, avGFP and every artificial
peak.

In words: instead of asking *"what is the fitted weight for residue K at column
113?"* — a question that has no answer in a protein the model has not been
trained on — the model asks *"how buried is this site, how far is it from the
chromophore, how destabilising is this substitution, how different are the two
side chains?"* Those questions have answers for **every** substitution in
**every** GFP, which is why the parameters move between proteins at all.

The 29 descriptors, in three groups (full list in `descriptor_manifest.json`):

| Group | What it contains | Source |
|---|---|---|
| **Structure** (18) | relative SASA, contact counts at 8 Å and 10 Å, weighted contact number, distance to the chromophore ring, distance to the barrel centroid, within-protein-standardised B-factor, 3-state secondary structure, chromophore flag, per-position ddG aggregates, ortholog conservation, extant-FP profile scores | the four experimental PDBs + the T-Coffee alignment |
| **Stability** (2) | Rosetta ddG for the substitution, plus a missingness indicator | upstream `ddG_predictions.csv` |
| **Chemistry** (9) | BLOSUM62, Δ hydropathy, Δ volume, Δ charge, Δ flexibility, Δ aromaticity, proline/glycine flags | computed |

Two blocks switch on context:

| Block | When | Why |
|---|---|---|
| per-`(position, residue)` offsets, ridge-shrunk toward the descriptor prediction | only when train and test share a coordinate frame | This is the capacity that makes one-hot models fail across proteins. Structurally zeroed off-frame. |
| censored saturating link, fitted **jointly** with `w` | always helps in-frame; neutral-to-harmful across frames | Reproduces the assay floor and the bright ceiling. |

## What the model assumes — read this before quoting the numbers

The cross-species comparison is **zero-shot in labels, not zero-shot in
structure.** The target protein contributes no training or validation label and
never selects a checkpoint — that is identical to the published protocol and is
what makes the comparison fair. But the model *does* use the target protein's
own structure and its Rosetta ddG table to build descriptors at prediction time.
The MLP and CNN baselines get sequence only.

That is the intended claim — "structure-informed beats sequence-only at
cross-protein transfer" — and it is a fair comparison in the sense that all
methods see the same *labels*. It is not a claim that the model needs nothing
about a new protein. To apply it to a fifth GFP you would need:

| Input | Cost | If unavailable |
|---|---|---|
| a structure | minutes, AlphaFold DB or a fold | an AlphaFold model works; the cgreGFP ProteinMPNN run already used `AF-D7PM05` rather than the crystal |
| Rosetta ddG | hours of compute | drop it: the `− ddG` ablation row still beats every published baseline (0.637 / 0.482 / 0.550 / 0.657) |
| nothing else | — | no MSA, no language model, no labels |

So the practical requirement for a new protein is **one structure**, and the
model degrades gracefully without ddG. Worth testing before relying on it: every
structure here is an experimental crystal, and whether AlphaFold models give the
same transfer quality is **not yet measured**.

## Why one-hot models cannot transfer (measured)

Fraction of `(position, residue)` weights a test variant needs that received **no
training gradient**:

| | within cgreGFP | → amacGFP | → ppluGFP | → avGFP |
|---|---|---|---|---|
| unseen in cgreGFP training | **1.0%** (≤2 obs) | 42.2% | 58.5% | 41.6% |

Within a landscape 94.5% of needed weights have ≥10 observations, which is why
MLP and CNN reach R² 0.91 there. Across species 42–59% are untrained and
contribute noise. A descriptor has a value for every substitution, seen or not.

## 1. Cross-species leave-one-out — frozen protocol

Spearman, best source condition per target, mean of seeds 42–46.

| model | params | cgreGFP | amacGFP | ppluGFP | avGFP |
|---|---:|---:|---:|---:|---:|
| published `mlp_small` | 302,209 | +0.411 | +0.419 | +0.050 | +0.545 |
| published `CNN_Jannis_OHE` | 4,698,881 | +0.102 | +0.162 | +0.050 | +0.547 |
| published best of any model (`aubin_linear`) | 4,721 | +0.525 | +0.450 | +0.195 | +0.630 |
| **this model, additive** | **31** | **+0.694** | **+0.555** | **+0.604** | **+0.711** |

Mean improvement: **+0.285 over MLP, +0.426 over CNN, +0.191 over the best
published model of any kind.** Ours is the best bar in **all 28** target-by-source
combinations.

![Cross-species transferability](cross_species_spearman.png)

*One panel per held-out protein. Within a panel, each group of four bars is one
training source combination; the filled/open circles underneath say which
proteins were in that combination. Green is this model. It is the tallest bar in
every group of all four panels. The ppluGFP panel is the clearest case: Aubin,
Linear and MLP sit near zero across every source, and this model sits near 0.6.*

R² — published best is *negative* on three of four targets (−0.746, −1.613,
−1.305); this model is **positive on all four**: +0.396, +0.221, +0.387, +0.219.

Averaged over all seven source conditions rather than the best one, the gap is
wider still (+0.671/+0.512/+0.567/+0.688 against `aubin_linear`'s
+0.438/+0.380/+0.176/+0.495).

The saturating link adds +0.003 Spearman here and costs R², so **across frames
the plain additive model is the one to use.**

## 2. Within natural cgreGFP — frozen 60/20/20 split

| model | params | Spearman | R² | Wasserstein | JS div | predicted at floor |
|---|---:|---:|---:|---:|---:|---:|
| descriptors only, additive | 31 | 0.750 | 0.462 | 0.413 | 0.514 | 0.6% |
| + per-position offsets | 1,571 | 0.859 | 0.597 | 0.363 | 0.464 | 0.8% |
| + post-hoc monotone link | 1,571 | 0.859 | 0.840 | 0.066 | 0.338 | 0.4% |
| + **jointly fitted** saturating link | 1,573 | 0.892 | 0.922 | 0.033 | 0.354 | 0.0% |
| + **censoring at the assay floor** | 1,573 | **0.925** | **0.913** | **0.024** | **0.043** | 43.0% |
| *true test distribution* | – | – | – | 0.000 | 0.000 | 33.3% |
| published `CNN_Jannis_OHE` | 4,698,881 | 0.900 | 0.912 | – | – | – |
| published `mlp_small` | 302,209 | 0.897 | 0.880 | – | – | – |

Three things are worth separating:

* A monotone map fitted **after the fact cannot change Spearman at all** (0.859 →
  0.859); it only repairs calibration (R² 0.597 → 0.840). Fitting the link
  **jointly** lets the weights adapt to the saturation and does move the ranking
  (0.859 → 0.892).
* **Censoring is what fixes the distribution.** 33.3% of test labels sit on
  exactly one value; a smooth link approaches the floor but never lands on it, so
  JS divergence stalls at 0.354. Clamping at the floor — zero extra parameters,
  and physically correct since the assay cannot report lower — brings JS to
  **0.043** and Spearman to **0.925**.
* The descriptor prior is worth **+0.031 Spearman** over the *same* per-position
  capacity fitted without it (0.859 vs 0.828).

**Caveat:** the published CNN/MLP figures are 10-fold cross-validation
(`docs/BENCHMARK_RESULTS.md`); the rows above are the frozen 60/20/20 test split.
`results/hurdle_neural_seed42_46` reports CNN R² 0.910 ± 0.004 on the frozen
split, consistent with 0.912, but a matched Spearman comparison on identical
folds is still owed before the 0.925-vs-0.900 claim is final.

## 3. Artificial peaks — 6×6, unscaled labels

Labels are `log10(brightness)` from `data/raw/aa/unscaled`, controls removed,
duplicate genotypes collapsed by `pseudocell_count`-weighted mean before the
log10. Every cgre-family variant is re-expressed against cgreGFP wild type, so
all six landscapes share one structure. Matched 2,508-record budget, seeds
42–46, 20% frozen test per landscape.

| arm | params | transfer (off-diagonal) | in-domain (diagonal) |
|---|---:|---:|---:|
| **descriptors (ours)** | **31** | **+0.536** | **+0.607** |
| `mlp_small`, the project's exact recipe | 302,209 | +0.471 | +0.579 |
| aligned one-hot ridge (matched-combiner control) | 4,701 | +0.445 | +0.548 |

Against the project's real MLP on identical splits and labels, ours wins **29 of
36 cells** (24 of 30 off-diagonal), by **+0.065 Spearman on transfer** and +0.028
in-domain, at 1/9,750 of the parameters. It is also far more stable: seed SD is
0.002–0.035 against the MLP's 0.007–0.053.

The margin here (+0.065) is much smaller than cross-species (+0.285), and that is
the expected pattern rather than a disappointment: all six of these landscapes
share one coordinate frame and one structure, so a one-hot model's weights
*do* transfer between them — only 0.5–3% of the `(position, residue)` weights a
peak needs are unseen in cgreGFP training, against 42–59% across species. The
descriptor representation helps most exactly where the frames differ.

The biggest peak gains are from the weak sources: training on cgre9708 or cgre132
and testing on cgre1338/cgre4111 improves by +0.16 to +0.21.

![Peak matrix](peak_matrix_spearman.png)

*Rows are the training source, columns the test landscape; the diagonal is
in-domain, everything off it is transfer. Left: this model. Middle: the
project's `mlp_small` on identical splits and labels. Right: the difference,
where blue means this model is better — 29 of 36 cells. Bold marks the best
source for each test column.*

## 4. Ablations — does structure actually help?

Cross-species Spearman, mean over all conditions and seeds.

| feature set | params | cgreGFP | amacGFP | ppluGFP | avGFP |
|---|---:|---:|---:|---:|---:|
| full | 23 | +0.670 | +0.496 | +0.560 | +0.677 |
| − structure | 13 | +0.601 | +0.337 | +0.385 | +0.679 |
| − Rosetta ddG | 21 | +0.637 | +0.482 | +0.550 | +0.657 |
| structure only | 12 | +0.593 | +0.443 | +0.540 | +0.602 |
| ddG only | 4 | +0.607 | +0.319 | +0.386 | +0.666 |
| chemistry only (matched-capacity non-structural control) | 11 | +0.496 | +0.254 | +0.290 | +0.621 |

Removing structure costs 0.069 / 0.159 / 0.175 / −0.002. Structure-only beats
chemistry-only on all four targets. The effect is largest on **ppluGFP**, the
target the published models never solved (0.195) — at 19.8% sequence identity to
cgreGFP, structure is most of what remains transferable.

Single-descriptor Spearman against the 1,169 natural cgreGFP single mutants:
**Rosetta ddG −0.598**, ProteinMPNN log p(mutant) +0.459, BLOSUM62 +0.324.

## 5. ProteinMPNN is optional, and not needed

ProteinMPNN conditional probabilities were generated for all four experimental
structures. Added to the descriptor set they change cross-species Spearman by
**+0.002** (best-condition mean) and cost a neural-network run per structure.

**Recommendation: ship without it.** It remains available behind
`scripts/structure_model/mpnn_features.py` and is reported as its own column.

## 6. Verified negative result: ESM-2 650M zero-shot

Against the 1,169 natural cgreGFP single mutants, ESM-2 650M wild-type masked
marginals reach Spearman **−0.014**.

This is not a bug. The cached matrix was checked against an independent
recomputation (maximum absolute difference **0.0000**, tokenisation verified as
`<cls>` + 235 residues + `<eos>`, mask at the correct offset). The wild-type
residue is recovered as the masked argmax at only **9.8%** of positions, and the
matrix *anti*-correlates with ProteinMPNN's positional constraint (−0.17).

ESM-2 650M carries no usable zero-shot signal for this protein family. This
matters for `docs/KERMUT_INTEGRATION.md`, which plans to use these scores as
Kermut's learned mean function.

## 7. Cost

| | per fit | hardware |
|---|---|---|
| this model, cross-species | **15 ms** | CPU, closed-form ridge |
| this model, within-landscape with link + censoring | ~20 s | CPU, full-batch L-BFGS |
| published `CNN_Jannis_OHE` | ~1,244 s | GPU |

The full 140-fit cross-species sweep runs in ~13 s on one CPU core; all 1,680
ablation fits in 48 s. Descriptors are one `(L, 20, 29)` tensor per protein
(~1 MB), against 7.4 GB *per gene* for the ESM residue caches — a variant is a
gather of a handful of rows, so there is no per-variant feature storage at all.

## Coordinate frames — resolved

Derived empirically and asserted in `scripts/structure_model/frames.py`:

```
sequence index (0-based into the gene's own reference) == aa_genotype_native position
alignment column (0-based, 246-column T-Coffee)        == aa_genotype_pseudo position
PDB residue number - 1                                 == sequence index
```

Verified on 5,086 ddG rows and 6,552 black-dot genotype tokens at 100%. Seven
amacGFP ddG rows (`I65*`) claim a wild type contradicting every reference and are
quarantined, not coerced.

Structure coverage after mapping: cgreGFP 231/235, amacGFP 227/238, avGFP
230/238, ppluGFP 214/222 — only disordered termini and two internal ppluGFP gaps
are missing. The fused chromophore (`GYS`/`CR2`) is split back onto its three
sequence positions by atom-name suffix, so the highest-effect sites keep real
geometry; `cgreGFP` and `ppluGFP2` number it at its first residue while `amacGFP`
and `avGFP` number it at the central tyrosine, so the offset is found by matching
the triad rather than assumed. `avGFP` 2WUR genuinely carries Q80R and I167T
relative to the reference; those are whitelisted and their geometry kept.

**B-factors are standardised within each protein.** Raw medians differ five-fold
(ppluGFP2 39.2, amacGFP 17.8, cgreGFP 11.8, avGFP 8.1), so a raw B-factor
descriptor acts as a protein-identity label. Geometry (SASA, contacts,
distances) is standardised *globally* instead, because those are physically
comparable between proteins.

## What is still owed

1. Wrap all three arms in a frozen `protocol.json` with `prepare → run → finalize`.
2. Matched within-landscape comparison on identical folds for the 0.925-vs-0.900 Spearman claim.
3. The designed black-dot panel, the published failure case (pooled 0.370, pplu 0.114) — not yet run here.
4. Unit tests for frame round-trips, descriptor determinism, and off-frame zeroing of the position block.
5. Register the final folder in `docs/EXPERIMENT_TIMELINE.md` or `scripts/check_experiment_index.py` will fail.
