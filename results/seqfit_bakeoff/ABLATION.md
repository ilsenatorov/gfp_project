# Structural descriptors versus sequence-only, matched

One pipeline, one seed (42), identical splits, readout, optimiser,
decay grid and metrics. **Only the descriptor tensor changes.** This is
the comparison the bake-off could not make, because the published
structure-model figures are best-of-seven-sources averaged over five
seeds while ours were a single source and seed.

## Arms

| arm | features | what it asks |
|---|---:|---|
| `seq16` | 16 | the sequence-only control (the bake-off's C0) |
| `geometry_only` | 12 | how far do crystal geometry + WCN get alone |
| `ddg_only` | 5 | how far does Rosetta ddG get alone |
| `stage29` | 30 | the structure model's own feature content, defect included |
| `stage29_minus_geometry` | 19 | its published structure ablation, re-run here |
| `seq16+geometry` | 27 | **does geometry add on top of sequence?** |
| `seq16+ddg` | 20 | **does Rosetta ddG add on top of sequence?** |
| `seq16+geometry+ddg` | 31 | both |
| `everything` | 45 | the union |

## Result

| arm | features | cross_easy | cross_hard | mean rho |
|---|---:|---:|---:|---:|
| `seq16` | 16 | +0.616 | +0.421 | **+0.519** |
| `geometry_only` | 12 | +0.588 | +0.550 | **+0.569** |
| `ddg_only` | 5 | +0.617 | +0.432 | **+0.525** |
| `stage29` | 30 | +0.704 | +0.602 | **+0.653** |
| `stage29_minus_geometry` | 19 | +0.638 | +0.484 | **+0.561** |
| `seq16+geometry` | 27 | +0.661 | +0.583 | **+0.622** |
| `seq16+ddg` | 20 | +0.651 | +0.482 | **+0.566** |
| `seq16+geometry+ddg` | 31 | +0.664 | +0.599 | **+0.632** |
| `everything` | 45 | +0.686 | +0.588 | **+0.637** |

### Calibration (R-squared)

| arm | cross_easy | cross_hard |
|---|---:|---:|
| `seq16` | +0.275 | -0.028 |
| `geometry_only` | +0.309 | +0.221 |
| `ddg_only` | +0.221 | +0.034 |
| `stage29` | +0.260 | +0.221 |
| `stage29_minus_geometry` | +0.302 | +0.068 |
| `seq16+geometry` | +0.392 | +0.182 |
| `seq16+ddg` | +0.305 | +0.042 |
| `seq16+geometry+ddg` | +0.397 | +0.198 |
| `everything` | +0.412 | +0.158 |

### Published baselines on the same two cells

| model | cross_easy | cross_hard |
|---|---:|---:|
| aubin_linear | +0.448 | +0.172 |
| mlp_small | +0.340 | -0.048 |
| CNN_Jannis_OHE | +0.102 | -0.007 |

## Reading

- `seq16` +0.519 versus `stage29` +0.653: **-0.134** for the sequence-only set, at 16 features against 30.
- adding geometry to `seq16`: **+0.103**
- adding ddg to `seq16`: **+0.047**
- adding geometry+ddg to `seq16`: **+0.113**
- adding everything to `seq16`: **+0.118**

## Caveats

- Two cells, one seed. This isolates the feature set cleanly but
  cannot speak to seed or source variability.
- `stage29` carries the published feature content including the
  extant-MSA lookup defect, so its `pssm_*` columns are zero for
  amacGFP and avGFP. Arms prefixed `seq16` use the fixed lookup.
  Part of any `seq16` advantage is therefore that fix, not the
  absence of structure.
- The structure arms use the target protein's own crystal
  structure and Rosetta table at prediction time. They are
  zero-shot in labels, not in structure.
- `st_wcn` and `bfactor_z` are standardised per protein upstream,
  so they can act partly as protein-identity labels.
- The artificial-peak cell is excluded; see the module docstring.
