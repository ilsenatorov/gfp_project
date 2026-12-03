# GFP data: sources and approved inputs

**Start here when choosing data for a new experiment.** Files were reorganized without changing their bytes or fitness values.

## Folder layout

- `raw/aa/`: original supplied/published AA tables and protein references.
- `raw/nt/`: original supplied nucleotide tables.
- `processed/aa/`: cleaned, calibrated AA datasets and the historical model-ready cache.
- `processed/nt/`: reserved for derived nucleotide tables; currently empty of datasets.

`raw` means unchanged input as received from the authors, not necessarily unprocessed instrument output: published AA tables already aggregate measurements. Mixed AA/NT panel tables live in `aa` because their unit is a protein construct; their NT columns are retained.

## Which fitness values to use

| Dataset | Approved input | Fitness target |
|---|---|---|
| Natural cgreGFP | [Original AA table](raw/aa/amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv), filter `gene == cgreGFP` | `log10(replicates_mean_brightness)` |
| amacGFP and ppluGFP | [WT-control-rescaled table](processed/aa/amac_pplu_wt_control_rescaled.csv) | `scaled_WTctrl_fit__log10` |
| Four artificial cgre peaks + 11 Minis | [Cleaned AA table](processed/aa/cgre_peaks_and_minis_clean.csv) (original: `240228_aadata_new-cgres-err1.csv`) | `log_brightness` |
| Designed black-dot panel | [WT-control-rescaled panel](processed/aa/black_dots_wt_control_rescaled.csv) | `rescaled` |
| avGFP (historical assay) | [Original AA table](raw/aa/avGFP__rf_aminoacid_genotypes_to_brightness.csv) | `log_brightness`; cross-protein calibration unresolved |

The artificial peaks are `cgre132`, `cgre1338`, `cgre4111`, `cgre9708`. The 11 Minis are `cgre13`, `cgre83`, `cgre121`, `cgre567`, `cgre575`, `cgre626`, `cgre985`, `cgre1414`, `cgre2880`, `cgre3224`, `cgre900x`. The historical name “12minis” does not imply 12 usable Mini landscapes.

## Provenance and calibration

Published natural GFP tables and original black dots come from [Heterogeneity of the GFP fitness landscape and data-driven protein design](https://elifesciences.org/articles/75842) and the [paper repository](https://github.com/aequorea238/Orthologous_GFP_Fitness_Peaks). Specific local-source attribution below includes collaborator information supplied by Anastasia.

**Black dots:** original microscopy `fiji_value` → the paper repository notebook named `lgs12_predictions_testing` maps microscope values to FACS-library values (`fiji_library_values`) → Louisa Gonzalez Somermeyer rescales using WT controls (`rescaled`). The exact notebook path/revision and calibration coefficients are not yet recorded locally; this is collaborator-confirmed provenance, not a reconstruction performed during cleanup. `aubin_fitness` and `katya_fitness` are predictions, not experimental labels.

Use the 264-construct panel as a separate external challenge set initially. Existing audits found 12 overlaps with natural/peak/Minis records: resolve duplicates before combining training data or evaluating generalization.

**avGFP:** the historical assay lacks the shared WT controls. The collaborator also reports that avGFP needs different excitation, so cross-library avGFP measurements cannot automatically establish a common fluorescence scale.

**Artificial peaks and Minis:** use the supplied cleaned AA `log_brightness` directly. The corresponding NT files are retained for provenance; do not substitute a newly computed NT weighted mean for the selected AA labels. The exact AA processing/calibration notebook still needs confirmation.

**Older 231118 tables:** legacy, more strictly filtered subsets of the same measurements. They are not WT-control-rescaled: they contain `log_brightness` only. They have 19,864 peak rows and 3,840 Minis rows, with the same practical value range as the selected table. They overlap the selected table by about 96% of peak rows and 81% of Minis rows (gene + AA genotype); current experiments use the 240228-derived table.

## File-by-file inventory

Every dataset/reference file currently present is listed below. SHA-256 checksums, row counts, columns and old-to-new paths are in [file_inventory.json](file_inventory.json).

| File | Description | Where it came from |
|---|---|---|
| [raw/aa/amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv](raw/aa/amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv) | Published amino-acid genotype/brightness table; unchanged source release. | eLife 75842; Orthologous_GFP_Fitness_Peaks repository |
| [raw/aa/avGFP__rf_aminoacid_genotypes_to_brightness.csv](raw/aa/avGFP__rf_aminoacid_genotypes_to_brightness.csv) | Published amino-acid genotype/brightness table; unchanged source release. | eLife 75842; Orthologous_GFP_Fitness_Peaks repository |
| [raw/nt/amacGFP_cgreGFP_ppluGFP2__final_nucleotide_genotypes_to_brightness.csv](raw/nt/amacGFP_cgreGFP_ppluGFP2__final_nucleotide_genotypes_to_brightness.csv) | Published nucleotide-genotype measurements; unchanged source release. | eLife 75842; Orthologous_GFP_Fitness_Peaks repository |
| [raw/nt/avGFP__rf_nucleotide_genotypes_to_brightness.csv](raw/nt/avGFP__rf_nucleotide_genotypes_to_brightness.csv) | Published nucleotide-genotype measurements; unchanged source release. | eLife 75842; Orthologous_GFP_Fitness_Peaks repository |
| [raw/nt/240228__ntdata_cgre132_c075-genotypes__err1__cgreWTgates.csv](raw/nt/240228__ntdata_cgre132_c075-genotypes__err1__cgreWTgates.csv) | Original supplied nucleotide-level table for cgre132; includes measurement/gate information. | Project/collaborator supplied; exact producer and preprocessing notebook not yet recorded. |
| [raw/nt/240228__ntdata_cgre1338_c075-genotypes__err1__cgreWTgates.csv](raw/nt/240228__ntdata_cgre1338_c075-genotypes__err1__cgreWTgates.csv) | Original supplied nucleotide-level table for cgre1338; includes measurement/gate information. | Project/collaborator supplied; exact producer and preprocessing notebook not yet recorded. |
| [raw/nt/240228__ntdata_cgre4111_c075-genotypes__err1__cgreWTgates.csv](raw/nt/240228__ntdata_cgre4111_c075-genotypes__err1__cgreWTgates.csv) | Original supplied nucleotide-level table for cgre4111; includes measurement/gate information. | Project/collaborator supplied; exact producer and preprocessing notebook not yet recorded. |
| [raw/nt/240228__ntdata_cgre9708_c075-genotypes__err1__cgreWTgates.csv](raw/nt/240228__ntdata_cgre9708_c075-genotypes__err1__cgreWTgates.csv) | Original supplied nucleotide-level table for cgre9708; includes measurement/gate information. | Project/collaborator supplied; exact producer and preprocessing notebook not yet recorded. |
| [raw/nt/240228__ntdata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv](raw/nt/240228__ntdata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv) | Original supplied nucleotide-level table for cgre12minis; includes measurement/gate information. | Project/collaborator supplied; exact producer and preprocessing notebook not yet recorded. |
| [raw/aa/references/protein_seqs.fa](raw/aa/references/protein_seqs.fa) | Protein reference sequences used to reconstruct native AA genotypes; reference data, not fitness measurements. | Existing project reference collection; exact compilation source not yet confirmed. |
| [processed/aa/amac_pplu_wt_control_rescaled.csv](processed/aa/amac_pplu_wt_control_rescaled.csv) | Preferred amacGFP/ppluGFP measurements rescaled to cgreGFP WT controls. | Louisa Gonzalez Somermeyer, collaborator-provided WT-control calibration of published measurements. |
| [processed/aa/cgre_peaks_and_minis_clean.csv](processed/aa/cgre_peaks_and_minis_clean.csv) | Selected cleaned AA table: 4 large artificial peaks + 11 Minis; 30,321 rows, 30,320 unique genotypes. | Collaborator-supplied 240228 AA processing of corresponding peak/Minis NT data; exact processing notebook unconfirmed. |
| [processed/aa/231118_aadata__cgre132-1338-9708-4111_clean.csv](processed/aa/231118_aadata__cgre132-1338-9708-4111_clean.csv) | Legacy cleaned AA subset of four large peaks; 19,864 rows. | Supplied 231118 table; unchanged. |
| [processed/aa/231118_aadata__cgre12minis_clean.csv](processed/aa/231118_aadata__cgre12minis_clean.csv) | Legacy cleaned AA subset of Minis; 3,840 rows including WT-control rows. | Supplied 231118 table; unchanged. |
| [raw/aa/elife-75842-data8-v3_black_dots.csv](raw/aa/elife-75842-data8-v3_black_dots.csv) | Original designed-variant microscopy panel (264 constructs); contains AA and ancillary coding-NT columns. | eLife 75842, source data 8 v3; provenance confirmed by Anastasia. |
| [processed/aa/black_dots_wt_control_rescaled.csv](processed/aa/black_dots_wt_control_rescaled.csv) | 264 designed variants: 60 amac, 96 cgre, 108 pplu; experimental calibration plus prediction columns. | Original eLife black dots → lgs12_predictions_testing notebook microscope-to-FACS calibration → Louisa WT-control rescaling (collaborator account). |
| [processed/aa/baseline_v1/sequences.csv](processed/aa/baseline_v1/sequences.csv) | Historical model-ready AA sequences, targets and frozen splits; old NT-derived artificial targets. | Generated by scripts/prepare_data.py; frozen historical cache, not regenerated during cleanup. |
| [processed/aa/baseline_v1/exclusions.csv](processed/aa/baseline_v1/exclusions.csv) | Historical rejected records and exclusion reasons. | Generated by scripts/prepare_data.py; frozen historical cache, not regenerated during cleanup. |
| [processed/aa/baseline_v1/manifest.json](processed/aa/baseline_v1/manifest.json) | Historical input/output hashes, software versions and split metadata. | Generated by scripts/prepare_data.py; frozen historical cache, not regenerated during cleanup. |

## Historical results and compatibility

`processed/aa/baseline_v1/` is a historical cache, including old artificial targets. It is not the recommended input for new peak/Minis experiments. Its contents and splits were preserved unchanged; it remains Git-ignored. Running jobs retain their existing frozen datasets.

The former top-level aliases and compatibility folders have been removed. Every retained dataset now has one canonical path under `raw/aa`, `raw/nt`, or `processed/aa`; new code should use those paths directly. Historical result reports may mention the former names as migration provenance, but they do not represent additional datasets.

The 17 epistasis tables were removed from the repository dataset collection at Anastasia’s request and preserved under `/data/users/akolchina/gfp_project/data_cleanup_archive_20261202/`. Older `231118_*_clean.csv` tables were already absent by migration time and were not restored. These tables are not recommended inputs.

Some files were already locally deleted before this cleanup; they were not recovered or silently substituted. Their names are recorded in the inventory. The only recreated missing paths are compatibility aliases for the approved amac/pplu rescaled table.

Documentation files: this README is the dataset guide; `file_inventory.json` is the migration/provenance ledger; `processed/nt/README.md` explains the empty NT output folder.

## Remaining provenance questions

- Exact producer/notebook/revision for peak/Minis NT → selected AA processing.
- Exact notebook revision and WT-control calibration coefficients for the black-dot panel.
- Original compilation source for `protein_seqs.fa`.
