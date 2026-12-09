# Structural descriptors versus sequence-only: the full comparison

One pipeline, one tensor swap. Splits, sigmoid readout, L-BFGS
settings, decay grid, warm start, seed and metrics are identical across
arms; **only the descriptor columns differ**. That is what makes these
numbers a comparison of feature sets rather than of implementations.

| arm | features | what it is |
|---|---:|---|
| `seq16` | 16 | sequence only: chemistry, BLOSUM62, alignment conservation, PSSM. No PDB, no Rosetta table. |
| `stage29` | 30 | the structure model's own feature content, defect included. |
| `seq16+geometry+ddg` | 31 | the union: does structure still add on top of *working* sequence features? |

## Cross-species transfer, by protein

Frozen leave-one-out protocol in full: 4 targets x 7 source
conditions x 5 seeds = 140 cells per arm. The target contributes no
training labels anywhere.

### Mean over all seven source conditions and five seeds

| target | `seq16` | `stage29` | `seq16+geom+ddg` | structure gain |
|---|---:|---:|---:|---:|
| cgreGFP | +0.633 | +0.687 | +0.693 | **+0.055** |
| amacGFP | +0.353 | +0.504 | +0.511 | **+0.150** |
| ppluGFP | +0.402 | +0.575 | +0.582 | **+0.174** |
| avGFP | +0.696 | +0.696 | +0.709 | **+0.000** |
| **all** | **+0.521** | **+0.616** | **+0.624** | **+0.095** |

### Best single source per target (mean of 5 seeds)

| target | source | `seq16` | `stage29` | `seq16+geom+ddg` |
|---|---|---:|---:|---:|
| cgreGFP | avGFP | +0.652 | +0.706 | +0.709 |
| amacGFP | cgreGFP | +0.360 | +0.531 | +0.546 |
| ppluGFP | cgreGFP | +0.421 | +0.602 | +0.599 |
| avGFP | cgreGFP | +0.714 | +0.714 | +0.736 |

### Does the gain depend on how many sources you have?

| sources | cells | `seq16` | `stage29` | gain |
|---:|---:|---:|---:|---:|
| 1 | 60 | +0.521 | +0.615 | +0.094 |
| 2 | 60 | +0.521 | +0.616 | +0.095 |
| 3 | 20 | +0.521 | +0.616 | +0.096 |

### Paired, cell by cell

- **structure vs sequence**: mean +0.095, median +0.097, wins **122/140**, range -0.046 to +0.201
- **union vs sequence**: mean +0.103, median +0.098, wins **135/140**, range -0.039 to +0.196
- **union vs structure**: mean +0.008, median +0.011, wins **105/140**, range -0.040 to +0.038

### Calibration

| arm | mean R-squared |
|---|---:|
| `seq16` | -0.383 |
| `stage29` | -0.462 |
| `seq16+geometry+ddg` | -0.199 |

For reference, the published baselines on these cells reach R-squared
of -28.2 (`aubin_linear`, cgreGFP<-amacGFP) and -238.8 (ppluGFP<-cgreGFP).
Every arm here is positive or near zero, because the saturating link
bounds predictions to the training range. That part is the readout,
not the features.

## Artificial peaks, 6x6

Frozen peak protocol: 6 sources x 6 target landscapes x 3 seeds.
Every variant is re-expressed against **cgreGFP** wild type, because a
cgre peak has no crystal structure of its own and this is how the
structure model handles peaks. Both arms use that frame, so the
comparison stays matched.

### `seq16` -- Spearman, mean of seeds 42-44

| source \ target | cgreGFP | cgre132 | cgre1338 | cgre4111 | cgre9708 | Minis |
|---|---:|---:|---:|---:|---:|---:|
| **cgreGFP** | *+0.674* | +0.517 | +0.532 | +0.598 | +0.395 | +0.330 |
| **cgre132** | +0.641 | *+0.506* | +0.485 | +0.540 | +0.381 | +0.303 |
| **cgre1338** | +0.671 | +0.518 | *+0.536* | +0.598 | +0.391 | +0.320 |
| **cgre4111** | +0.673 | +0.515 | +0.536 | *+0.598* | +0.402 | +0.332 |
| **cgre9708** | +0.639 | +0.515 | +0.484 | +0.553 | *+0.375* | +0.271 |
| **Minis** | +0.609 | +0.430 | +0.475 | +0.547 | +0.320 | *+0.528* |

### `stage29` -- Spearman, mean of seeds 42-44

| source \ target | cgreGFP | cgre132 | cgre1338 | cgre4111 | cgre9708 | Minis |
|---|---:|---:|---:|---:|---:|---:|
| **cgreGFP** | *+0.754* | +0.646 | +0.583 | +0.628 | +0.528 | +0.489 |
| **cgre132** | +0.676 | *+0.624* | +0.446 | +0.501 | +0.542 | +0.375 |
| **cgre1338** | +0.752 | +0.634 | *+0.593* | +0.636 | +0.520 | +0.469 |
| **cgre4111** | +0.742 | +0.597 | +0.590 | *+0.639* | +0.493 | +0.473 |
| **cgre9708** | +0.663 | +0.614 | +0.435 | +0.493 | *+0.528* | +0.338 |
| **Minis** | +0.681 | +0.508 | +0.533 | +0.586 | +0.417 | *+0.591* |

### `seq16+geometry+ddg` -- Spearman, mean of seeds 42-44

| source \ target | cgreGFP | cgre132 | cgre1338 | cgre4111 | cgre9708 | Minis |
|---|---:|---:|---:|---:|---:|---:|
| **cgreGFP** | *+0.753* | +0.644 | +0.581 | +0.629 | +0.526 | +0.503 |
| **cgre132** | +0.675 | *+0.621* | +0.444 | +0.501 | +0.538 | +0.390 |
| **cgre1338** | +0.751 | +0.633 | *+0.591* | +0.635 | +0.518 | +0.475 |
| **cgre4111** | +0.738 | +0.594 | +0.587 | *+0.637* | +0.491 | +0.488 |
| **cgre9708** | +0.662 | +0.612 | +0.432 | +0.493 | *+0.523* | +0.354 |
| **Minis** | +0.690 | +0.515 | +0.536 | +0.593 | +0.422 | *+0.591* |

Diagonal cells (trained and tested on the same landscape) are starred.

### Summary

| arm | transfer (off-diagonal) | in-domain (diagonal) | mean R-squared |
|---|---:|---:|---:|
| `seq16` | +0.484 | +0.536 | -3.137 |
| `stage29` | +0.553 | +0.622 | -2.701 |
| `seq16+geometry+ddg` | +0.555 | +0.619 | -2.545 |

- **structure vs sequence on transfer cells**: mean +0.069, wins **78/90**, range -0.061 to +0.165

The strongly negative R-squared on this surface affects every arm
equally and is a label-scale problem, not a model problem: peak floors
sit at 1.69-1.76 while natural cgreGFP sits at 2.77, and a link fitted
to one landscape's range cannot reach another's. The peak
characterisation work traced this to a 2.74x plate gain between the
collaborator tables.

## Speed

Median of 5 fits after a discarded warm-up, on the 14,709-record
cgreGFP<-amacGFP cell. Timing a single fit is not a measurement: the
first fit in a process pays BLAS and autograd warm-up, which inflated
one arm from 0.2 s to 5.4 s in an earlier run.

| arm | features | params | median fit | min | max |
|---|---:|---:|---:|---:|---:|
| `seq16` | 16 | 17 | 0.114 s | 0.113 s | 0.116 s |
| `stage29` | 30 | 31 | 0.353 s | 0.351 s | 0.355 s |
| `seq16+geometry+ddg` | 31 | 32 | 0.300 s | 0.300 s | 0.303 s |

One-off descriptor build, measured separately:

| tensor | time | needs |
|---|---:|---|
| sequence (16 columns) | 0.27 s | reference FASTA, two alignments |
| structure (29 columns) | 5.84 s | 4 crystal PDBs, Rosetta ddG table, Biopython SASA |

So the structural arm costs about 22x more to prepare and 2-3x more
per fit. Both are irrelevant next to the published baselines: `mlp_small` is ~5 s per fit on CPU and `CNN_Jannis_OHE` ~1,244 s on GPU.

## Verdict

**Cross-species: structure wins.** +0.095 Spearman on average, winning 122 of 140 matched cells.
**Peaks 6x6: structure wins**, +0.069 on transfer (+0.553 against +0.484).
**Speed: sequence wins**, but by an amount that does not matter -- tenths of a second either way.

The practical reading: if the target protein has a structure and a ddG table, use them. The sequence-only set is the right choice only when it does not -- which is the case for any protein outside these four, and for every artificial peak if you decline to borrow cgreGFP's structure.

## Caveats

- `stage29` carries the published feature content **including** the
  extant-MSA lookup defect, so its `pssm_*` columns are zero for
  amacGFP and avGFP. Fixing it would likely *raise* the structural
  arm, so the gains reported here are if anything conservative.
- The structural arms use the target protein's own crystal structure
  and Rosetta table at prediction time. They are zero-shot in labels,
  not in structure.
- `st_wcn` and `bfactor_z` are standardised per protein upstream, so
  they can act partly as protein-identity labels.
- **On the peak surface the sequence-only arm partly collapses.** Measured at
  seed 42, its predictions fall below the project's own
  ``prediction_sd_ratio < 0.05`` gate in **5 of 36** cells (cgreGFP->Minis
  reaches 0.00), against **1 of 36** for the structural arm, and its ratios are
  broadly lower elsewhere. Its peak Spearman is therefore real but rests in
  places on variation far smaller than the data's, so "conservation ties MLP on
  peaks" should not be read as equal usefulness. Cross-species ratios are
  healthy for both arms.
- Neither arm here carries per-position offsets or a censored output
  head, so none of these numbers should be compared to the structure
  model's published within-landscape or 6x6 figures.

