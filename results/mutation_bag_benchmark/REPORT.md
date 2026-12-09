# Mutation descriptors versus one-hot encoding

Status: complete — 108 fits (18 matched splits × six arms).

Submitted as Slurm array 731 (18 jobs, no user-imposed concurrency cap), with report job 736 depending on successful completion. Each job runs six matched arms for one source/seed. Slurm schedules tasks according to available resources and cluster policy.

Six training landscapes × six frozen test landscapes; seeds 42–44. 2,508 training and 836 source-validation records per fit. Same labels and IDs as [the CNN/MLP transfer benchmark](../peak_log_raw_brightness_seed42_44/REPORT.md).

Linear and MLP compare positional OHE against summed structural/chemical mutation descriptors plus mutation count. The bag CNN applies shared 1×1 convolutions to mutations and sums masked outputs; it has no arbitrary mutation ordering. Its topology differs from the sequence CNN. All neural arms are retrained using the same CNN training recipe to separate encoding from training-duration effects. No saturating link is added.

Descriptor scaling uses training mutations only. Missing structure features are zero-filled; all mutations remain represented by the mutation-count feature. WT has an empty bag.

## Matched Spearman comparison

Cells are mean ± SD; best training source per test column is bold.

### Linear_OHE

![Linear_OHE](Linear_OHE.png)

### Linear_bag

![Linear_bag](Linear_bag.png)

### MLP_OHE

![MLP_OHE](MLP_OHE.png)

### MLP_bag

![MLP_bag](MLP_bag.png)

### CNN_OHE

![CNN_OHE](CNN_OHE.png)

### CNN_bag

![CNN_bag](CNN_bag.png)

[Per-seed metrics](per_seed_metrics.csv) · [Protocol](protocol.json)
