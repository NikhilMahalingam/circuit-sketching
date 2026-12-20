# Gate 6C follow-up · Does hierarchical scoring help on Qwen IOI?

**Yes for full-grid margin fidelity across individual runs. No for compact accuracy.** With squared margin matching held fixed, hierarchical scores lowered circuit–model distance (CMD) in all five seed pairs. Mean CMD fell by 29.46%. Under the 642-edge cap, ordinary MAttr answered five more prompts correctly on average out of 512. At exactly 116 edges, ordinary MAttr won every pair.

The practical choice depends on the goal. Use hierarchical scores to match the full model's margins across sizes on this task. For small circuits that answer IOI questions correctly, ordinary scores were a stronger and cheaper starting point.

## What changed

The original [Gate 6C comparison](GATE6C_TRANSFER_REPORT.md) used receiver sharing in both training arms. This follow-up keeps its squared-margin objective and changes only the score parameterization. Ordinary MAttr learns 179,749 independent scores. Hierarchical MAttr learns a shared score for each of 1,033 destination inputs plus an individually trainable centered residual for each edge.

Each pair used the same Qwen2.5-0.5B weights, 10,000 MIB IOI discovery pairs, cached full-model targets, row and sparsity draws, 5,000 Adam updates at 0.05, and sigmoid top-k at temperature 0.5. Both arms used float32 and zero residual penalty. Qwen weights stayed frozen. We reused Gate 6C's saved hierarchical evaluations and its 512 confirmation prompts.

## Five paired runs

All differences are hierarchical minus ordinary. Lower CMD and full-vocabulary KL are better. Higher IOI accuracy is better. Accuracy compares the correct name to the competing name. The edge counts below are after connectivity pruning.

| Seed | Ordinary CMD | Hierarchical CMD | Δ CMD | Ordinary accuracy | Hierarchical accuracy | Δ points | Edges ordinary / hierarchical |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.02256 | 0.01588 | −0.00667 | 99.41% | 95.90% | −3.52 | 642 / 642 |
| 43 | 0.04815 | 0.04120 | −0.00695 | 99.61% | 97.07% | −2.54 | 641 / 642 |
| 44 | 0.02941 | 0.01039 | −0.01902 | 98.44% | 99.61% | +1.17 | 642 / 642 |
| 45 | 0.02876 | 0.01926 | −0.00950 | 99.22% | 99.02% | −0.20 | 641 / 642 |
| 46 | 0.01768 | 0.01664 | −0.00104 | 99.61% | 99.80% | +0.20 | 638 / 642 |
| **Mean** | **0.02931** | **0.02067** | **−0.00863** | **99.26%** | **98.28%** | **−0.98** | |

![Paired seed comparison of full-grid CMD, compact IOI accuracy and compact KL](results/mattr_transfer/gate6c_flat/seed_pairs.png)

Each line connects one matched pair. The right two panels use the 642-edge cap. Differences use unrounded values.

| Five-run mean | Ordinary | Hierarchical | Difference | Paired 95% prompt interval |
|---|---:|---:|---:|---:|
| CMD | 0.02931 | 0.02067 | −0.00863 | [−0.00998, −0.00712] |
| CPR | 0.98134 | 0.98869 | +0.00735 | [+0.00542, +0.00928] |
| Accuracy log-AUC | 0.98951 | 0.98426 | −0.00525 | [−0.00718, −0.00346] |
| Accuracy at cap | 99.26% | 98.28% | −0.98 pp | [−1.56, −0.47] pp |
| KL at cap | 0.36527 | 0.33687 | −0.02840 | [−0.04041, −0.01627] |

**Consistency.** Seed 44 contributed the largest CMD gain. Removing it still leaves a mean difference of −0.00604. Compact KL fell in three seeds, by 7.8% on average across all five. Compact accuracy improved in only two. Its sample standard deviation rose from 0.49 to 1.72 percentage points. CMD variability was similar (0.01158 ordinary, 0.01192 hierarchical).

## Why accuracy and CMD disagree

CMD measures how closely the circuit reproduces the full model's normalized margin across the entire retention grid. A correct answer can have the wrong margin. The official integration also gives wide intervals more weight. Summing the mean weighted CMD differences at nominal 20% and 50% retention gives −0.00834, about 97% of the net reduction. At the three smallest nominal fractions, ordinary scores had lower mean CMD contributions. This decomposition describes the observed curves and does not identify a causal mechanism.

| Retained-edge cap | Ordinary accuracy | Hierarchical accuracy | Δ points |
|---:|---:|---:|---:|
| 116 | 85.74% | 78.28% | −7.46 |
| 332 | 98.63% | 97.42% | −1.21 |
| **642** | **99.26%** | **98.28%** | **−0.98** |
| 996 | 98.95% | 98.28% | −0.66 |
| 1,638 | 98.16% | 98.63% | +0.47 |
| 3,541 | 98.91% | 99.34% | +0.43 |

The primary cap was 642 edges. Other sizes are descriptive. At 116 all ten circuits retained exactly 116 edges. At 642 ordinary runs retained up to four fewer edges. The accuracy advantage of ordinary scoring at small sizes therefore cannot be attributed to ordinary circuits using more edges.

## Secondary check on the existing ensembles

Averaging five rankings reversed the CMD comparison. Ordinary MAttr reached **0.00894 CMD and 98.83% accuracy** versus **0.01652 and 95.51%** for hierarchical MAttr. At the primary cap hierarchy still had lower KL (0.3032 versus 0.3432). A mean of five individual CMD scores and the CMD of a single averaged ranking answer different questions. These two ensembles reuse the same ten runs. They provide no independent replication or basis for a new variance threshold.

## Evidence limits and recommendation

The paired intervals use 5,000 resamples within IOI templates, sharing prompt indices across all rankings. They condition on the trained rankings and exclude uncertainty from training new models. The controls were added after the Qwen results were known. This is an exploratory comparison on a reused cohort. Gate 6C's registered decision remains **compact gain only** against absolute-order EAP-IG.

For the workshop paper, report the consistent single-run fidelity gain alongside the compact accuracy cost. The earlier GPT-2 compact result used a different objective and model. These data do not isolate which difference explains the reversal. Keep single runs as the primary comparison and reserve any future aggregation rule for a separate development cohort.

## Cost and verification

The flat campaign logged 7.52 hours from launch through analysis, including 6.43 hours in training across 25,000 updates. Saved hierarchical training stages totaled 7.09 hours, about 10% longer. Both peaked near 8.34 GiB of allocated CUDA memory on the RTX 3060. The campaigns ran separately, so the timing difference includes possible variation in machine load.

The follow-up audit checked the frozen source and dependency identities, both protocol hashes, all five streams, 1,000- and 5,000-update checkpoint hashes and raw score identities, and the 12 saved ranking evaluations. Replaying the prompt vectors reproduced the comparison tables and paired intervals.

[Runbook](GATE6C_RUNBOOK.md) · [Control protocol](results/mattr_transfer/gate6c_flat/control.json) · [Metrics](results/mattr_transfer/gate6c_flat/metrics.csv) · [Paired intervals](results/mattr_transfer/gate6c_flat/paired.csv) · [Curves](results/mattr_transfer/gate6c_flat/curves.csv) · [Compute](results/mattr_transfer/gate6c_flat/compute.csv) · [Audit script](scripts/gate6c/audit_flat.py)
