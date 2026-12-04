# RQ1: black-dot tests across three species

Status: submitted.

Condor DAG **126039** waits for expanded RQ1 to complete, then evaluates the same checkpoints on the additional tests and generates all 13-column matrices. One CPU job; no GPU or additional training required.

Same MLP checkpoints, five seeds, training mixtures and budgets as the [expanded RQ1 experiment](../REPORT.md). No additional training.

| Test | Held-out sequences |
|---|---:|
| Black cgre | 17 |
| Black amac | 60 |
| Black pplu | 108 |
| All black dots (pooled) | 185 |

The amac/pplu black dots are absent from every parent dataset record. Fitness is the `rescaled` experimental column. The cgre test retains its original 17 held-out records; training/validation cgre black dots are excluded from evaluation.

The pooled score is calculated over all 185 predictions, not the mean of three species scores. It is affected by differences between species and their unequal counts; separate species columns are provided alongside it. Every training row uses the same tests.

PNG/PDF matrices retain all existing test columns, with three new columns: Black amac, Black pplu and All black dots. Cells show mean ± SD, with black text and bold column leaders.
