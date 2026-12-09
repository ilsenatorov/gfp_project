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
| **Artificial peaks 6×6** (ρ, transfer, off-diagonal mean) | 0.471 | – | **0.595** | **+0.124** |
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

### What the saturating link actually is

```
score      = b + w . SUM_i z_i                      (unbounded, latent)
brightness = max(floor, lo + span * sigmoid(score))
```

`lo` and `span` are fitted; `floor` is not fitted — it is the assay's detection
limit, taken as the minimum training label.

The functional form is not a convenience. For a two-state protein the folded
fraction is `1 / (1 + exp(-dG/RT))`, a logistic function of stability, and only
folded protein fluoresces, so `brightness = background + full_brightness x
folded_fraction` has exactly this shape. `score` then stands in for stability in
arbitrary units, which fits the finding that the strongest single descriptor is
Rosetta ddG (rho = 0.598 alone). Mutations add up in *energy*; the curve turns
energy into brightness. In fitness-landscape terms this is **global epistasis**:
much of the apparent interaction between mutations is an artefact of a monotone
nonlinearity rather than biochemical interaction (Sarkisyan et al. 2016 on the
avGFP landscape; Otwinowski, McCandlish & Plotkin 2018; MAVE-NN, Tareen et al.
2022).

Fitted on natural cgreGFP: `floor` 2.771, `lo` -12.85, `span` 17.37, so the
curve runs to `lo + span` = **4.52** — against a measured wild type of 4.497 and
a data maximum of 4.603. The model recovers the assay's bright ceiling without
being told it.

Two honest qualifications. The data occupy [2.77, 4.60] while the fitted curve
spans [-12.85, 4.52], so only its upper part is used and everything with
`score < ~2` is pushed onto the floor by the clamp: in practice this behaves as
a ramp with two stops rather than a symmetric S. And the thermodynamic reading
*motivates* the form without being demonstrated here — `score` is on an
arbitrary scale and was never checked against real stabilities. The upstream
repository ships DSC/DSF melting temperatures for cgre, amac, pplu and av, so
that check is available and has not been done.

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
* **Inside one protein the descriptors add almost nothing.** Against a properly
  fitted control — the same per-position columns, jointly ridged, with no
  descriptors at all — they are worth +0.000 additively (0.859 vs 0.859) and
  +0.007 in the full model (0.924 vs 0.917). An earlier version of this report
  claimed +0.031 against a weaker two-stage control; that comparison was unfair
  and the number is withdrawn.

  This sharpens rather than weakens the story. Within a protein the work is done
  by the per-position weights and the link; across proteins those weights cannot
  transfer at all, and the descriptors are the whole model. The two claims are
  cleanly separable:

  | | within cgreGFP | cross-species |
  |---|---|---|
  | descriptors only | 0.750 | **0.641** |
  | per-position weights only | 0.859 | not defined — no shared frame |
  | both | 0.859 | — |

  So the within-protein win over MLP and CNN is attributable to the **censored
  saturating link**, not to the descriptors, and should be described that way.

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
| **descriptors + position offsets (ours)** | **1,431** | **+0.595** | **+0.671** |
| descriptors only | 31 | +0.536 | +0.607 |
| position offsets only (no descriptors) | 1,402 | +0.524 | +0.625 |
| `mlp_small`, the project's exact recipe | 302,209 | +0.471 | +0.579 |
| aligned one-hot ridge | 4,701 | +0.445 | +0.548 |

**Against MLP we win all 36 of 36 cells, by +0.124 Spearman on transfer**, at
1/211 of the parameters.

All six cgre landscapes share **one** coordinate frame and one structure, so the
per-position block is legitimate here and must be switched on — unlike the
cross-species setting, where it is structurally absent. Switching it on is worth
**+0.059** on transfer (0.536 → 0.595). The hybrid also beats *either* component
alone: descriptors alone 0.536, positions alone 0.524, together 0.595. The two
carry different information.

![Peak matrix](peak_matrix_spearman.png)

*Rows are the training source, columns the test landscape; the diagonal is
in-domain, everything off it is transfer. Left: this model. Middle: the
project's `mlp_small` on identical splits and labels. Right: the difference,
blue where this model is better — all 36 cells. Bold marks the best source for
each test column.*

### Why the peak margin is smaller than the cross-species margin

Two separate reasons, and neither is "the method does not transfer".

**1. Transfer to a peak is already at that peak's in-domain ceiling.** Comparing
the best transfer result for each test landscape against training on that
landscape directly (descriptor-only arm):

| test | in-domain | best transfer | % of ceiling |
|---|---:|---:|---:|
| cgreGFP | 0.746 | 0.737 | 99% |
| cgre132 | 0.596 | 0.608 | 102% |
| cgre1338 | 0.535 | 0.542 | 101% |
| cgre4111 | 0.643 | 0.624 | 97% |
| cgre9708 | 0.551 | 0.564 | 102% |
| Minis | 0.572 | 0.488 | 85% |

For four of six, transferring from *other* landscapes is as good as or better
than that landscape's own training data. There is almost no headroom left for a
better transfer method. Compare cross-species, where transfer reached only 75%
of the cgreGFP ceiling — that gap is why the cross-species gain is four times
larger.

**2. The ceilings themselves are low, and mostly for an irreducible reason.**
In-domain learning curves (Spearman, mean of seeds 42–44):

| landscape | % dark | n=250 | n=1000 | n=2000 | n=4000 | n=6000 |
|---|---:|---:|---:|---:|---:|---:|
| cgreGFP (descr+pos) | 33.1 | 0.715 | 0.786 | 0.820 | 0.844 | 0.853 |
| cgre4111 (descr+pos) | 57.5 | 0.621 | 0.656 | 0.666 | 0.682 | 0.686 |
| cgre1338 (descr+pos) | 54.2 | 0.510 | 0.532 | 0.543 | 0.561 | 0.569 |
| cgre1338 (descriptors only) | 54.2 | 0.509 | 0.530 | 0.532 | 0.534 | 0.539 |

The descriptor-only model is **flat**: 24× more data buys cgre1338 just +0.030.
That is a representation ceiling, not a data shortage — and it is exactly why
the position block matters. With it, the curves keep climbing and have not
saturated at the largest budget available.

What caps the ceiling is the **dark fraction**. cgre1338 and cgre4111 have
54–58% of deduplicated variants sitting on the assay floor, against 13.7% for
cgre132 and 9.4% for cgre9708. Those variants are mutually tied in the truth, so
they carry almost no rank information. The ordering of the landscapes by
achievable Spearman follows the dark fraction closely. Measurement noise is
*not* the limit: replicate-based reliability gives a ceiling of ρ ≈ 0.99,
although only 540–724 genotypes per file carry replicates and that subset is
likely biased toward well-measured ones.

**Censoring does not transfer between peaks.** Clamping at the source's assay
floor — which works well within cgreGFP — costs up to −0.30 Spearman on
peak→peak and collapses cgre1338-sourced models to a constant. Each peak has its
own floor (1.69–1.76) and natural cgreGFP's is 2.77, so a floor fitted on the
source is simply the wrong threshold for the target. Censoring stays a
within-landscape device.

## 3b. Which descriptors are mutation-specific, and what each group buys

Of the 29 descriptors, **17 depend only on the position** and are therefore
identical for all 19 substitutions at that site; **12 depend on which amino acid
replaces which**.

| | descriptors |
|---|---|
| position only (17) | rel_sasa, n_contacts_8, n_contacts_10, dist_chromophore, dist_centroid, bfactor_z, ss_helix, ss_strand, ss_coil, is_chromophore, wt_glycine, wcn, pos_mean_ddg, pos_max_ddg, ortholog_conserved, pssm_wt, pssm_entropy |
| mutation-specific (12) | **ddg**, ddg_missing, blosum62, d_hydropathy, d_volume, d_charge, d_flexibility, mut_proline, mut_glycine, d_aromatic, mut_is_ortholog_residue, pssm_mut |

**Every geometric descriptor is position-only.** The structure is read once from
the wild type and never re-modelled for a mutant, so burial, contacts and
distances cannot distinguish an alanine from a tryptophan at the same site. The
one descriptor carrying mutation-specific *structural* information is **Rosetta
ddG**, which was computed per substitution with repacking — part of why it is
the strongest single feature. The rest of the mutation-specific group is
chemistry and evolutionary profile, not geometry.

Cross-species leave-one-out, best source per target, Spearman:

| feature set | params | cgreGFP | amacGFP | ppluGFP | avGFP | mean |
|---|---:|---:|---:|---:|---:|---:|
| all 29 | 31 | +0.694 | +0.555 | +0.604 | +0.711 | **+0.641** |
| position-only (17) | 19 | +0.627 | +0.490 | +0.573 | +0.650 | +0.585 |
| mutation-specific (12) | 14 | +0.629 | +0.349 | +0.415 | +0.703 | +0.524 |
| all minus geometry (18) | 20 | +0.668 | +0.405 | +0.459 | +0.741 | +0.568 |
| mutation-specific minus ddG (10) | 12 | +0.538 | +0.266 | +0.336 | +0.647 | +0.447 |
| published MLP | 302,209 | +0.411 | +0.419 | +0.050 | +0.545 | +0.356 |

Three things follow. Knowing only *how important a site is*, with no information
about which residue arrives, already beats MLP by **+0.23** — most of the
cross-species signal is positional. The two groups are complementary, not
redundant (0.585 and 0.524 separately, 0.641 together). And dropping geometry
costs 0.073, concentrated on amacGFP and ppluGFP, the two distant targets.

## 3c. What each layer buys inside one protein

Natural cgreGFP, frozen 60/20/20 split, test n = 4,904:

| model | params | ρ | R² | RMSE | JS div | predicted at floor |
|---|---:|---:|---:|---:|---:|---:|
| linear regression, position-only descriptors | 19 | 0.686 | 0.405 | 0.595 | 0.549 | 0% |
| linear regression on all descriptors | 31 | 0.750 | 0.462 | 0.566 | 0.514 | 0% |
| + jointly fitted sigmoid | 33 | 0.759 | 0.600 | 0.488 | 0.366 | 0% |
| + censoring | 33 | 0.759 | 0.600 | 0.488 | 0.366 | 0% |
| linear regression + per-position weights | 1,571 | 0.859 | 0.597 | 0.489 | 0.464 | 0% |
| + post-hoc monotone link | 1,571 | 0.859 | 0.840 | 0.309 | 0.338 | 0.2% |
| + jointly fitted sigmoid | 1,573 | 0.892 | 0.922 | 0.216 | 0.357 | 0% |
| **+ censoring (full model)** | **1,573** | **0.924** | **0.912** | 0.229 | **0.041** | 43.0% |
| control: per-position weights, no descriptors | 1,542 | 0.859 | 0.588 | 0.495 | 0.518 | 0% |
| control + sigmoid + censoring | 1,544 | 0.917 | 0.903 | 0.240 | 0.041 | 42.1% |
| published MLP (10-fold CV) | 302,209 | 0.897 | 0.880 | | | |
| published CNN on OHE (10-fold CV) | 4,698,881 | 0.900 | 0.912 | | | |

Reading the ladder: a plain ridge on descriptors reaches 0.750. Per-position
weights take it to 0.859 and are the single biggest step. A monotone link
applied *afterwards* leaves Spearman untouched at 0.859 and only repairs
calibration (R² 0.597 → 0.840); fitting the same curve *jointly* moves the
ranking to 0.892. Censoring adds nothing to the descriptor-only rows, because
those predictions never reach the floor anyway, but on top of the per-position
model it is what produces the atom at the detection limit: JS divergence 0.357 →
0.041 and ρ 0.892 → 0.924.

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
