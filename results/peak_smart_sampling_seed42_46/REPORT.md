# Smarter source sampling for artificial peaks

Status: prepared.

- Models: Aubin, Linear, MLP, CNN on OHE; seeds 42–46. Existing training settings unchanged.
- Sources: other three artificial peaks + 11 Minis + cgre black dots, optionally natural cgreGFP. Target peak always excluded.
- Selection: smallest Hamming distance to target WT, or smallest distance to any target sequence. Seed breaks ties; smaller budgets are nested. No enforced source balance in distance-selected training.
- Nearest-target selection knows test sequences but never their labels (**transductive**); WT-reference selection does not consult target sequence distributions.
- Validation is source-only, sampled independently of distance, fixed across budgets; equally sized across arms. Frozen target tests unchanged.
- Budgets: 5,000 / 10,000 / 15,000 / maximum matched to WT availability. WT-only baseline sampled randomly and reused across arms.
- Maximum without natural cgre: 19,613 / 17,176 / 17,752 / 19,613 for cgre132 / cgre1338 / cgre4111 / cgre9708. With natural cgre: 19,613 for all.
- At maximum, a limiting mixture is fully selected: distance cannot change its membership. Smaller budgets test the sampling advantage.
- Exact nearest-neighbour computation uses sparse mutation overlaps, bounded-memory blocks; no approximation.

1640 fits; 410 GPU fits.

[Budgets](budgets.csv) · [Source counts](sample_counts.csv) · [Audit](split_audit.csv) · [Protocol](protocol.json).

## Submission

Condor DAG **123064**, submitted 3 December 2026. **1,640 fits: 410 GPU / 1,230 CPU**; concurrent limits 20 GPU / 40 CPU for this DAG. All 410 task/seed split audits passed.

Exact Hamming implementation verified against brute-force distances and zero self-distances. Full artifacts, distances and selected record IDs: `/data/users/akolchina/gfp_project/peak_smart_sampling_seed42_46/`.

[Source contributions](SOURCE_COUNTS.md): training/validation counts from each large peak, Minis and black dots; exact Mini counts in CSV.

**[Preliminary non-CNN results](preliminary_cpu/REPORT.md)** — complete five-seed Aubin, Linear and MLP comparisons; CNN pending.
