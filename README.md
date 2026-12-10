# GFP fluorescence prediction

This repository contains datasets, models and experiments for predicting GFP
fluorescence from protein sequence. Start with the links below; detailed methods
live in the linked reports.

## Latest results and data statistics

- **[Global epistasis with structural features: four-protein leave-one-out transfer](results/ge_structural_ortholog_leave_one_out_seed42_46/REPORT.md)** — companion to the four-protein leave-one-out design; five seeds, frozen draws and test records reused unchanged.
- **[Structure-aware mutation-descriptor model](results/structure_model_preliminary/REPORT.md)** — a 31-parameter model on protein-agnostic mutation descriptors (experimental structures, Rosetta ddG, chemistry). On the frozen four-protein leave-one-out protocol it beats MLP by **+0.285 Spearman** and CNN by **+0.426**, and is the best model in all 28 target-by-source combinations; ppluGFP goes 0.195 → 0.604. Within natural cgreGFP it reaches 0.925 Spearman / 0.913 R² against CNN's 0.900 / 0.912, at 1/3,000 of the parameters and on CPU. Preliminary.

- **[Why cgreGFP is a better training source than another peak](results/peak_characterization/REPORT.md)** · **[interactive version](https://claude.ai/artifact/24t9hP8zcKnw4T7GcRWBxJ)** ([local copy](results/peak_characterization/peak_explorer.html)) — two things decide transfer and cgreGFP has both: it sits closest to every peak, and 46 % of it is dark so it can teach what breaks. Proved by removing each in turn — match the distance and **cgreGFP loses 8 of 10 head-to-heads**; at identical distance the more fragile source wins **5 of 6**, +0.079 Spearman. Size, library complexity and mutational diversity are all ruled out. Also finds raw `brightness` differs **2.74x** between collaborator plates, which accounts for most of the negative transfer R2 in the published matrices.

- **[RQ1 matrices on log10 raw brightness](results/peak_matrix_raw_seed42_46/REPORT.md)** — five seeds; matrix 2 includes cgre1338 and cgre4111 (marked available-size exception), and matrix 3 includes eight feasible pairs. Slurm extension: 50 additional fits.
- **[Does fluorescence scaling explain WT transfer?](results/peak_rank_normalized_seed42_44/REPORT.md)** — matched rank-normalized MLP targets, 2,508 training sequences, three seeds.
- **[Raw brightness versus scaled fluorescence](results/peak_raw_brightness_seed42_44/REPORT.md)** — completed matched MLP comparison; three seeds, Spearman heatmaps and paired differences.

- **[Calibrated black-dot panel](results/additional_proteins_audit/REPORT.md):** 264 designed variants and audit results.

- **[Classification + regression report](results/classification_regression_overview/REPORT.md)**

- **[Artificial-peak transferability](results/peak_minis_transfer_selected_aa_seed42_46/REPORT.md)**
- **[Smarter sampling for peak transfer](results/peak_smart_sampling_seed42_46/REPORT.md)** — sequence-distance selection, with/without natural cgre.

- **[Source selection for artificial-peak transfer](results/peak_selection_transfer_seed42_46/REPORT.md)**

- **[Data statistics and figures](docs/DATA_STATISTICS.md)** · **[Data guide and inventory](data/README.md)**
- **[cgreGFP classification + regression](results/valley_mlp_cgre_seed42_46/REPORT.md)**
- [Extended artificial-peak transferability — complete](results/extended_peak_transfer_seed42_46/REPORT.md): WT/peak/other directions, source-only validation, MLP/CNN, five seeds, three matched training budgets; all 270 fits completed.
- **[Prediction versus training-set size — both experiments complete](docs/TRAINING_SIZE_SATURATION.md):** natural GFP species and artificial peaks → natural cgreGFP, together on one page; MLP/CNN, five seeds, 500 completed fits.
- **[cgreGFP acquisition benchmark — complete](results/cgre_active_learning_seed42_44/REPORT.md):** eight sampling strategies, CNN and MLP ensemble, three seeds; all 48 trajectories completed.
- [Joint neural hurdle models](results/hurdle_neural_seed42_46/REPORT.md): existing shared-encoder classifier/regressor results, with matched direct regressors.
- [Proposed library-level AL](docs/LIBRARY_LEVEL_ACTIVE_LEARNING.md): selecting parents and erPCR conditions; a research proposal, not a completed experiment.

[![Sequence counts across GFP landscapes](results/dataset_sequence_counts/sequence_counts_slide.png)](docs/DATA_STATISTICS.md)

## Start here

**Earlier plate-experiment previews (incomplete, 18 November 2026):**
[14,709 cgreGFP training sequences](results/cross_protein_pool_size_seed42_46/preliminary/README.md) ·
[7,350 cgreGFP training sequences](results/cross_protein_pool_size_cgre7350_seed42_46/preliminary/README.md).
These show available random and acquisition results for Aubin, MLP and CNN;
missing rounds and incomplete seed averages are marked explicitly.

| If you want to… | Open this |
|---|---|
| Find the latest experiment or the pictures plotted most recently | **[Experiment timeline and figure finder](docs/EXPERIMENT_TIMELINE.md)** |
| Understand or share the experimental data | [Data and preprocessing](docs/DATA_AND_BASELINES.md) |
| Reproduce the standard cgreGFP benchmark | [Benchmark results](docs/BENCHMARK_RESULTS.md) |
| Compare transfer among cgreGFP, amacGFP, ppluGFP and avGFP | [Four-protein leave-one-out report](results/ortholog_leave_one_out_seed42_46/RESULTS.md) |
| Predict each GFP after adding its own labelled records to mixtures of the other proteins | [Target-included four-protein results](results/ortholog_target_included_seed42_46/RESULTS.md) |
| Rotate each of four artificial cgreGFP peaks through the central role | [Artificial-peak transfer report and live status](results/artificial_peak_holdout_seed42_46/RESULTS.md) |
| Add labelled target-protein sequences iteratively | [Target-adaptation report](results/target_adaptation_complete_report/README.md) |
| Simulate random or acquisition-selected laboratory plates | [Full cgreGFP pool-size report](results/cross_protein_pool_size_seed42_46/REPORT.md) ([acquisition status](results/cross_protein_pool_size_seed42_46/STATUS.md)) · [7,350-source report](results/cross_protein_pool_size_cgre7350_seed42_46/REPORT.md) ([acquisition status](results/cross_protein_pool_size_cgre7350_seed42_46/STATUS.md)) |
| Compare acquisition strategies on amacGFP | [Preliminary amacGFP AL benchmark status and protocol](results/amac_active_learning_seed42_44/STATUS.md) |
| Compare acquisition strategies on cgreGFP | [Completed cgreGFP AL benchmark](results/cgre_active_learning_seed42_44/REPORT.md) |
| Compare prediction versus training-set size | [Species and artificial-peak saturation, with figures](docs/TRAINING_SIZE_SATURATION.md) |
| Reuse the pool-size code | [Pool-size implementation guide](docs/POOL_SIZE_EXPERIMENT.md) |
| Inspect fluorescence distributions and distribution-aware predictors | [cgreGFP predictor study](results/cgre_predictor_study/REPORT.md) |
| Compare epistatic fractions by mutation count | [cgreGFP, ppluGFP and amacGFP epistasis plot](results/epistasis_by_mutation_count/REPORT.md) |
| Follow the experiments by scientific question | [Experiment catalog](docs/EXPERIMENT_CATALOG.md) |
| Browse every result folder, including archives and incomplete runs | [Complete chronological inventory](docs/EXPERIMENT_TIMELINE.md#complete-result-folder-inventory) |

## Data

**[Dataset guide: approved inputs, fitness columns, file inventory and provenance](data/README.md).**

Original supplied files are organized into `data/raw/aa/` and `data/raw/nt/`.
Cleaned and calibrated tables are in `data/processed/aa/`; `processed/nt/`
is reserved for derived nucleotide tables. Original filenames are preserved;
selected processed tables have descriptive names.

### Raw experimental inputs

The versioned input files are in [`data/raw/`](data/raw/). They contain the
original amino-acid and nucleotide genotype tables, fluorescence measurements
and reference FASTA sequences. Files retain their source-specific schemas,
replicates and measurement scales.

Use the raw folder when sharing the original experimental records or auditing
provenance.

### Model-ready dataset

Historical benchmarks used the deterministic processed table (the old path
remains a local compatibility alias):

```text
data/processed/aa/baseline_v1/sequences.csv
```

Each row contains the protein background, canonical genotype, complete protein
sequence, log10 fluorescence target, provenance, stable identifiers and a
frozen `train`, `validation` or `test` assignment. Duplicate measurements are
aggregated and rejected source rows are recorded separately.

`baseline_v1` is generated locally and is not committed because the main CSV is
approximately 88 MB. The historical preprocessing entry point is:

```bash
python scripts/prepare_data.py
```

The generated directory contains:

- `sequences.csv`: 168,046 retained model-ready records;
- `exclusions.csv`: rejected rows and explicit reasons;
- `manifest.json`: input/output hashes, software versions, counts and overlap checks.

This cache contains historical NT-derived artificial targets. Do not use it as
the default source for new artificial-peak experiments or regenerate it over a
running experiment's frozen data. See [Data and baselines](docs/DATA_AND_BASELINES.md)
for the historical preparation method, and the [data guide](data/README.md) for
the currently approved inputs.

For new artificial-peak and Minis work, use the selected expanded
[`240228_aadata_new-cgres-err1.csv`](data/processed/aa/240228_aadata_new-cgres-err1.csv)
and its supplied `log_brightness`. For amac/pplu use
[`amac_pplu__aadata_rescaled_by_WTctrls.csv`](data/processed/aa/amac_pplu__aadata_rescaled_by_WTctrls.csv):
`scaled_WTctrl_fit__log10`; for black dots use
[`predictions.csv`](data/processed/aa/predictions.csv):
`rescaled`.
Existing result folders remain tied to their recorded `baseline_v1` input and
must be rerun before being described as results from this expanded source.

## Experimental design in one page

The project uses several related designs. Their names indicate what is added to
training:

| Design | What changes after the initial fit? | Target sequences added? |
|---|---|---:|
| Supervised baseline | Nothing; one fit on a fixed training set | No |
| Source-pool active learning | The acquisition rule selects more records from the source pool | No |
| Target adaptation | 96 labelled target records are selected and added per round | Yes |
| One-shot target control | 960 randomly sampled target records are added once | Yes |
| Pool-size experiment | Independent models are trained on nested random target subsets of increasing size | Yes |
| Acquisition pool-size experiment | Independent models are trained on cumulative target subsets selected by distance and uncertainty | Yes |

The pool-size experiment is **not active learning**: target order is randomly
frozen before training and no acquisition score is used. Each plotted point is
a new model trained from scratch on the fixed source data plus the cumulative
target subset.

Unless a report explicitly states otherwise:

- test records are frozen before fitting and never enter training, validation
  or acquisition;
- compared methods share the same test records and label budgets;
- multi-seed reports use seeds 42–46;
- plots show mean performance and variability across those seeds;
- machine-readable per-run and summary CSVs accompany the report.

## Main model families

| Display name | Implementation |
|---|---|
| Aubin 1–10–1 | Positional one-hot model with the published 1–10–1 head |
| Linear | Additive positional one-hot regression |
| MLP | Fully connected nonlinear positional one-hot model |
| CNN on OHE | Convolutional model operating on positional one-hot sequences |
| Embedding models | MLP, Ridge or XGBoost on ESM-2 or ProteinBERT representations |
| Global epistasis with structural features | Per-mutation-token additive effect shared across proteins through the alignment column, plus a network on chemistry and structure (`scripts/ge_structural/`) |

Cross-protein positional models use an explicit reference alignment; alignment
gaps are represented by zero feature vectors. Exact architectures and training
settings are documented in the report linked to each experiment.

## Quick start

```bash
git clone https://github.com/kalininalab/gfp_project.git
cd gfp_project
conda env create -f environment.yml
conda activate gfp-benchmark
python -m unittest discover -s tests -v
python scripts/prepare_data.py
python scripts/train_aubin.py \
  --gene cgreGFP \
  --output results/aubin_cgreGFP_seed42
```

Run commands from the repository root. `prepare_data.py` refuses to overwrite a
non-empty processed directory, protecting an existing frozen dataset.

| Workflow | Instructions |
|---|---|
| Data generation and baseline definitions | [Data and baselines](docs/DATA_AND_BASELINES.md) |
| One-hot, ESM and CNN benchmarks | [Running models](docs/RUNNING_MODELS.md) |
| Non-AL transfer experiments | [Transfer experiments](docs/TRANSFER_EXPERIMENTS.md) |
| Source-pool active learning | [Transfer active learning](docs/TRANSFER_ACTIVE_LEARNING.md) |
| Iterative and one-shot target adaptation | [Target adaptation](docs/TARGET_ADAPTATION.md) |
| Random target-pool size experiments | [Pool-size experiment](docs/POOL_SIZE_EXPERIMENT.md) |
| Manuscript-described 80/20 comparison | [Paper reproduction](docs/PAPER_REPRODUCTION.md) |

The environment is pinned in [`environment.yml`](environment.yml). Full CNN
workloads require an NVIDIA GPU. HTCondor wrappers contain paths for the LSV
cluster and must be adjusted for another installation.

## Repository layout

| Path | Contents |
|---|---|
| `data/raw/` | Versioned experimental inputs and reference sequences |
| `data/processed/aa/` | Selected cleaned/calibrated AA data and historical baseline cache |
| `scripts/` | Preprocessing, models, training, evaluation and plotting |
| `docs/` | Methods, reproduction instructions and the experiment catalog |
| `results/` | Selected reports, summary tables and publication figures |
| `tests/` | Split, indexing, label-alignment and architecture checks |
| `condor/` | LSV-cluster job descriptions and wrappers |
| `esm_embeddings/` | Generated embedding caches; ignored because of their size |

Large checkpoints, per-fit predictions, Condor logs and generated embeddings
are kept outside Git. Published result directories contain the reports and
machine-readable summaries needed to interpret each figure.
