# Gate 6C · Does faithful Hierarchical MAttr transfer to Qwen?

**Registered decision — Compact gain only.** On Qwen2.5-0.5B, the five-run margin-matching ensemble answered 489 of 512 IOI prompts correctly at 642 retained edges. Absolute-order EAP-IG answered 373 correctly at exactly the same size. The ensemble gained 116 correct answers on balance, but its full-grid circuit–model distance (CMD) failed the prespecified non-inferiority test. The joint result on GPT-2 Small did not fully replicate.

[Audited tables and eight figures](results/mattr_transfer/gate6c/GATE6C_TRANSFER_REPORT.md) · [Decision](results/mattr_transfer/gate6c/decision.json) · [Final audit](results/mattr_transfer/gate6c/final_audit.json) · [Compatibility checks](GATE6C_COMPATIBILITY_AUDIT.md)

## Two separate tests

The reference was fixed on development data. Absolute ordering gave EAP-IG a CMD of 0.01403 versus 0.66444 for signed ordering. Both tests below compare margin matching with that absolute-order reference on a separate 512-prompt confirmation sample. Differences are ensemble minus reference.

| Registered outcome | Estimate | Paired 95% interval | Required bound | Decision |
|---|---:|---:|---|---|
| IOI accuracy gain at 642 edges | +22.66 pp | +19.14 to +26.17 pp | Lower bound above 0 | Passed |
| CMD change over all sizes | +0.002728 | −0.000547 to +0.005770 | Upper bound below +0.005 | Failed |

Lower CMD means closer agreement with the full model's normalized answer margin across circuit sizes. The observed increase was 19.8% relative to the reference. Its interval includes both zero and increases larger than the tolerance. The experiment therefore leaves open whether the methods have comparable CMD or the ensemble is meaningfully worse.

## What the circuits preserve

| Ranking | CMD ↓ | CPR | Accuracy log-AUC ↑ | IOI accuracy ↑ | KL ↓ |
|---|---:|---:|---:|---:|---:|
| Hierarchical MAttr, squared margin, five runs | 0.01652 | 0.9981 | 0.9674 | 95.51% | 0.3032 |
| Hierarchical MAttr, original loss, five runs | 2.86518 | 3.8633 | 0.9761 | 98.24% | 0.5357 |
| EAP-IG, absolute | 0.01379 | 0.9932 | 0.8540 | 72.85% | 0.5234 |
| EAP-IG, signed | 0.68911 | 1.6877 | 0.9806 | 100.00% | 1.2050 |

The first three metrics summarize rankings across sizes. The last two use exactly 642 retained edges (0.357% of 179,749). IOI accuracy compares two names. KL measures divergence from the full next-token distribution. CPR near one can hide deviations in opposite directions.

**The training objective transferred.** Holding receiver grouping and seed streams fixed, squared margin matching cut ensemble CMD by 99.4% versus maximizing the logit difference. All five seed pairs showed lower CMD. The ensemble gave up 2.73 accuracy points at 642 edges (95% interval −4.49 to −1.17). A large CPR under the original loss reflects amplified margins. Signed EAP-IG achieved perfect two-name accuracy here, alongside the largest compact KL.

**The comparison depends on circuit size.** At the primary cap, margin matching reduced KL by 42.1% relative to absolute-order EAP-IG. Its accuracy advantage narrowed as more edges became available. The other caps are descriptive.

| Edge cap | Actual edges, margin / absolute | Margin | Absolute EAP-IG | Signed EAP-IG |
|---:|---:|---:|---:|---:|
| 116 | 116 / 116 | 79.88% | 20.90% | 71.29% |
| 332 | 331 / 332 | 89.65% | 42.19% | 99.22% |
| 642 | 642 / 642 | 95.51% | 72.85% | 100.00% |
| 996 | 990 / 996 | 97.85% | 90.04% | 100.00% |
| 1,638 | 1638 / 1638 | 99.22% | 95.31% | 100.00% |
| 3,541 | 3541 / 3541 | 100.00% | 99.61% | 100.00% |

![Compact accuracy by budget](results/mattr_transfer/gate6c/figures/compact_fraction.png)

**Where the CMD difference arose.** On the official nominal grid, the margin ensemble tracked the full model more closely at the four smallest fractions through 1%. At 20% and 50%, its normalized margins were 1.0140 and 0.9855, versus 0.9936 and 1.0100 for absolute EAP-IG. Those two grid points together added 0.00334 to the paired CMD difference after trapezoidal weighting. Gains elsewhere partly offset this. The official grid weights broad intervals heavily and uses nominal fractions before pruning. The compact test uses actual retained edges.

![Normalized faithfulness across circuit sizes](results/mattr_transfer/gate6c/figures/faithfulness.png)

## What averaging changed

| Seed | Margin CMD | Original CMD | Margin accuracy | Original accuracy |
|---|---:|---:|---:|---:|
| 42 | 0.01588 | 3.24161 | 95.90% | 98.24% |
| 43 | 0.04120 | 3.22814 | 97.07% | 100.00% |
| 44 | 0.01039 | 3.28881 | 99.61% | 100.00% |
| 45 | 0.01926 | 3.26339 | 99.02% | 100.00% |
| 46 | 0.01664 | 3.21411 | 99.80% | 100.00% |

The margin ensemble lowered CMD from the member mean of 0.02067 to 0.01652 (paired difference −0.00416, 95% interval −0.00678 to −0.00189). Two individual runs achieved lower CMD than the ensemble. Seed 44 was the only one with CMD below the absolute EAP-IG reference. Selecting it after seeing confirmation results would bias the comparison.

**Every member beat the ensemble on compact accuracy.** Averaging ranks reduced accuracy from the member mean of 98.28% to 95.51% (−2.77 points, 95% interval −4.22 to −1.52). Mean pairwise Spearman correlation across seeds was 0.663 for margin matching and 0.272 for the original loss. Higher agreement across the entire ranking did not guarantee a better compact prefix.

## Design and compute

- Frozen Qwen2.5-0.5B on MIB IOI. Both training arms used the same receiver hierarchy with zero residual penalty, 10,000 discovery pairs, 5,000 updates per run and seeds 42–46. Row and sparsity streams matched within seed. Each ensemble averaged ordinal positions with canonical tie-breaking.
- The confirmation protocol fixed 14 rankings and 5,000 paired bootstrap draws stratified by IOI template. Intervals describe prompt variability conditional on these rankings. They do not quantify uncertainty from retraining five new seeds.
- The 31 logged attempts totaled **20.44 hours** of recorded wall time on an RTX 3060, including **14.71 hours** in training stages. The logs count 50,000 main optimizer updates plus 30 smoke updates, 118,516 model forwards and 477,086 example-forwards. Peak CUDA allocation was **10.12 GiB**. The sum counts each recorded attempt once, excludes unlogged interruptions and idle time, and does not measure GPU utilization or physical VRAM occupancy.

## Implications for the paper

The strongest cross-model finding is that matching margins suppresses amplification while preserving high compact IOI accuracy. The compact advantage over absolute EAP-IG transferred. The full-grid CMD win and the compact benefit of rank averaging did not. Both training arms used the hierarchy, so this comparison cannot isolate the benefit of grouping on Qwen.

Keep the failed joint test in the paper. For a next experiment, hold Qwen fixed and test MCQA with the same objective comparison. Prespecify separate single-run and ensemble comparisons before inspecting results. This would test task transfer while keeping architecture fixed.

[Training protocol](results/mattr_transfer/gate6c/gate6c_training_protocol.json) · [Confirmation protocol](results/mattr_transfer/gate6c/gate6c_confirmation_protocol.json) · [Curves](results/mattr_transfer/gate6c/faithfulness.csv) · [Cost records](results/mattr_transfer/gate6c/compute.csv) · [Runbook](GATE6C_RUNBOOK.md)
