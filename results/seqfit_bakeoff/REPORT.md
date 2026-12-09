# Sequence-only architecture bake-off

**Status: a screen, not a result.** Three cells, one seed (42), five arms.
It ranks architectures; it cannot support a publication claim, and seed
fragility is invisible at n=1.

## The question

All five arms are additive in mutations and share one readout,
`y = lo + (hi-lo)*sigmoid(phi)` with no floor clamp and no censoring.
They differ only in where a substitution's effect comes from, so the
comparison isolates that choice.

| arm | effect(i) |
|---|---|
| C0 | `w . z_i`, 16 sequence-only descriptors (the control) |
| C1 | measured source effect at `(column, wt, mut)`, hierarchically shrunk |
| C2 | context-scaled: `softplus(window) * (w . z_i)`, no alignment needed |
| C3a | C0 plus a rank-1 pairwise term, `J(c,c') = u_c u_c'` |
| C3b | C0 plus one shrunk scalar per column pair seen >= 5 times |

## Result

| arm | params | cross_easy | cross_hard | peak | mean rho |
|---|---:|---:|---:|---:|---:|
| C0 | 17 | +0.616 | +0.421 | +0.605 | **+0.548** |
| C1 | 2 | +0.485 | +0.335 | +0.483 | **+0.434** |
| C2 | 333 | +0.455 | +0.203 | +0.608 | **+0.422** |
| C3a | 278 | +0.564 | +0.439 | +0.598 | **+0.534** |
| C3b | 28-3381 | +0.636 | +0.422 | +0.605 | **+0.554** |

### Published baselines on the same cells

| model | cross_easy | cross_hard | peak |
|---|---:|---:|---:|
| aubin_linear | +0.448 | +0.172 | -- |
| mlp_small | +0.340 | -0.048 | +0.561 |
| CNN_Jannis_OHE | +0.102 | -0.007 | -- |

### Calibration (R-squared)

| arm | cross_easy | cross_hard | peak |
|---|---:|---:|---:|
| C0 | +0.275 | -0.028 | +0.222 |
| C1 | +0.299 | -0.829 | +0.113 |
| C2 | +0.033 | -2.074 | +0.203 |
| C3a | +0.323 | -0.376 | +0.213 |
| C3b | +0.315 | -0.106 | +0.225 |
| *aubin_linear* | -28.157 | -238.771 | -- |
| *mlp_small* | -16.437 | -45.630 | -- |

### Cost and coverage

| cell | arm | fit s | params | rho covered | mutation mass covered | pair mass covered |
|---|---|---:|---:|---:|---:|---:|
| cross_easy | C0 | 5.63 | 17 | +0.618 | 0.977 | 0.663 |
| cross_easy | C1 | 3.98 | 2 | +0.493 | 0.977 | 0.663 |
| cross_easy | C2 | 9.05 | 333 | +0.450 | 0.977 | 0.663 |
| cross_easy | C3a | 4.66 | 278 | +0.568 | 0.977 | 0.663 |
| cross_easy | C3b | 4.38 | 2598 | +0.637 | 0.977 | 0.663 |
| cross_hard | C0 | 6.26 | 17 | +0.442 | 0.931 | 0.726 |
| cross_hard | C1 | 3.54 | 2 | +0.338 | 0.931 | 0.726 |
| cross_hard | C2 | 7.56 | 333 | +0.229 | 0.931 | 0.726 |
| cross_hard | C3a | 6.83 | 278 | +0.470 | 0.931 | 0.726 |
| cross_hard | C3b | 3.58 | 3381 | +0.445 | 0.931 | 0.726 |
| peak | C0 | 3.82 | 17 | +0.605 | 1.000 | 0.332 |
| peak | C1 | 5.62 | 2 | +0.483 | 1.000 | 0.332 |
| peak | C2 | 4.62 | 333 | +0.608 | 1.000 | 0.332 |
| peak | C3a | 4.55 | 278 | +0.598 | 1.000 | 0.332 |
| peak | C3b | 3.57 | 28 | +0.605 | 1.000 | 0.332 |

## Decision

> Best mean Spearman across the three cells wins, unless another arm is within 0.02 and at least 10x faster or 10x smaller, in which case prefer the cheaper one. If no arm clears aubin_linear 0.450 on cross_easy, stop and report.

Highest mean Spearman: **C3b** (+0.554).

Rule selects: **C0** -- within 0.02 of C3b (+0.548 vs +0.554) and 118x smaller (17 vs 2002 mean parameters).

Stop condition: best arm on `cross_easy` reaches +0.636 against the published +0.448, so the sequence-only premise is not refuted.

Cells:

- **cross_easy** -- target-test mutation mass on source-observed columns 0.977
- **cross_hard** -- published disaster: aubin_linear rho 0.195, R2 -262.9; 19.8% identity
- **peak** -- natural cgreGFP -> artificial peak; frozen mlp_small comparator 0.5611

## What the table says

- **No arm that breaks additivity beats the additive control by enough to earn its parameters.** C3b edges C0 on `cross_easy` (+0.636 vs +0.616) and ties it elsewhere, for 153x the parameters; C3a is worse on `cross_easy` and better on `cross_hard`, netting out below C0.
- **C3a was genuinely fitted, not stuck.** Its pairwise gradient vanishes identically at `u = 0`, so an earlier run reported it matching C0 to sixteen digits. With the perturbed start it moves, and it still does not win.
- **C1 lost, against the pre-registered prediction that it would win or tie.** Looking up measured source effects scored +0.434 against the descriptor control's +0.548. This is one estimator for the idea (per-record mean deviation, one shrinkage constant shared across tiers), not its ceiling, but as specified it lost.
- **C2 splits by frame.** Best arm on the in-frame peak cell (+0.608) and worst across species (+0.203 on `cross_hard`), which is what an alignment-free local-context model should do if it is learning frame-specific context.
- **Coverage is not driving any of this.** Target mutation mass on source-observed columns is 0.93-1.00, and Spearman restricted to fully covered test variants is within 0.03 of the overall figure everywhere.
- **C3b has almost nothing to fit on the peak cell**: 11 pair parameters, because that task trains on 2,508 records. Its tie with C0 there is an absence of data, not evidence about couplings.

## Provenance

Frozen protocols are read-only. Splits, tests and alignments are
verified against the hashes each protocol records for itself.
- `ortholog`: /data/users/akolchina/gfp_project/ortholog_leave_one_out_v2_seed42_46_runs
  - warning: fitting code changed after freeze (not executed here): scripts/ortholog_holdout/common.py
  - warning: fitting code changed after freeze (not executed here): scripts/ortholog_holdout/prepare.py
  - warning: fitting code changed after freeze (not executed here): scripts/train_aubin.py
  - warning: dataset bytes changed after freeze; labels checked by check_label_consistency instead of by byte hash
  - 139272 labels cross-checked against the frozen runs' own predictions
- `peak`: /data/users/akolchina/gfp_project/peak_transfer_models_seed42_44
