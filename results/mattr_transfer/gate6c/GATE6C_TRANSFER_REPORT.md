# Gate 6C cross-model transfer

Gate 6B motivated this Qwen2.5-0.5B · MIB IOI transfer. Classification **Compact gain only**.

[Compatibility audit](../../../GATE6C_COMPATIBILITY_AUDIT.md)

Model revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. 179,749 real edges. Primary compact cap 642. Discovery D_Q 10.2091079, verified with 50 independent rows. Maximum clean and patched errors 4.39e-05 and 6.39e-05.

Training protocol `3f7e64d304ce14ffd5aee2f3e1250973ff33225615b9a346a0f17444e685e9da`. Confirmation protocol `24f14ba7d84b9701924d68ea220754b4777c1a7b88958290808dc6221b97f848`. Frozen reference eapig_qwen_abs, chosen by development CMD from {'eapig_qwen_abs': {'cmd': 0.014026289906073113, 'completed': '682ae5839f8ced6088029b365a7205c52db5a82cdd743bffa5600ec14cabb4ae', 'ranking': '0fb0070542e431b8b9d051e2106da37e4a1914ec1b641847e073acf5d3ed3100'}, 'eapig_qwen_signed': {'cmd': 0.6644367558791513, 'completed': 'cd283b15a9cc9d834665db151163b9022222d312c801f50e5dd7d848a2fbacd4', 'ranking': '8588655e66a0c78b1225b5e6bc676184efad371593f3c7a657d991b4cb84ab35'}}. Pilot CMD 0.0168341, continuation True. The confirmation cohort used 512 of 5916 eligible rows.

Ten H2 trajectories used paired rows and uniform relative k, 5,000 updates, float32, Adam at 0.05, sigmoid top-k, and gamma 0. Both ensembles average five ordinal rankings and break ties by canonical edge index.

CMD point and interval {'first': 0.016515500339664806, 'comparator': 0.013787668766232705, 'difference': 0.0027278315734321004, 'interval': [-0.0005469974872233937, 0.005769532095776977], 'unstable': 0}. Relative CMD change 19.78457431551312%. Non-inferiority: False. Superiority (interval below zero): False. The +0.005 margin is 36.264288653680666% of reference CMD.

Capped accuracy point and interval {'first': 0.955078125, 'comparator': 0.728515625, 'difference': 0.2265625, 'interval': [0.19140625, 0.26171875], 'unstable': 0}. Primary-cap KL and agreement are listed with the other compact results.

## Official full-grid metrics

| key | seconds | cmd | cpr | accuracy_log_auc |
| --- | --- | --- | --- | --- |
| m1q_ens5 | 638.453 | 0.0165155 | 0.998123 | 0.967406 |
| b1q_ens5 | 564.362 | 2.86518 | 3.86334 | 0.976084 |
| eapig_qwen_abs | 541.39 | 0.0137877 | 0.993196 | 0.853957 |
| eapig_qwen_signed | 542.294 | 0.689108 | 1.68771 | 0.980611 |
| m1q_s42 | 540.587 | 0.0158809 | 1.00564 | 0.972433 |
| m1q_s43 | 543.965 | 0.0412005 | 0.961444 | 0.985999 |
| m1q_s44 | 545.02 | 0.0103904 | 1.00439 | 0.988485 |
| m1q_s45 | 541.13 | 0.0192588 | 0.982378 | 0.980214 |
| m1q_s46 | 540.427 | 0.0166443 | 0.989626 | 0.994165 |
| b1q_s42 | 547.449 | 3.24161 | 4.23969 | 0.969641 |
| b1q_s43 | 546.831 | 3.22814 | 4.22672 | 0.977602 |
| b1q_s44 | 548.883 | 3.28881 | 4.28762 | 0.993147 |
| b1q_s45 | 545.315 | 3.26339 | 4.26191 | 0.973094 |
| b1q_s46 | 545.932 | 3.21411 | 4.21222 | 0.973025 |

## Primary compact budget

| key | actual_edges | accuracy | kl | sign_agreement | top1_agreement |
| --- | --- | --- | --- | --- | --- |
| m1q_ens5 | 642 | 0.955078 | 0.303153 | 0.955078 | 0.763672 |
| b1q_ens5 | 642 | 0.982422 | 0.535729 | 0.982422 | 0.806641 |
| eapig_qwen_abs | 642 | 0.728516 | 0.523358 | 0.728516 | 0.576172 |
| eapig_qwen_signed | 642 | 1 | 1.20497 | 0.996094 | 0.833984 |
| m1q_s42 | 642 | 0.958984 | 0.308277 | 0.958984 | 0.771484 |
| m1q_s43 | 642 | 0.970703 | 0.300666 | 0.970703 | 0.783203 |
| m1q_s44 | 642 | 0.996094 | 0.359275 | 0.992188 | 0.837891 |
| m1q_s45 | 642 | 0.990234 | 0.392264 | 0.990234 | 0.828125 |
| m1q_s46 | 642 | 0.998047 | 0.323859 | 0.994141 | 0.839844 |
| b1q_s42 | 642 | 0.982422 | 1.34133 | 0.982422 | 0.785156 |
| b1q_s43 | 642 | 1 | 5.84818 | 0.996094 | 0.794922 |
| b1q_s44 | 642 | 1 | 4.045 | 0.996094 | 0.796875 |
| b1q_s45 | 642 | 1 | 4.28338 | 0.996094 | 0.804688 |
| b1q_s46 | 642 | 1 | 4.5849 | 0.996094 | 0.804688 |

## Ensemble compared with its constituent seeds

| ensemble | metric | first | comparator | difference | interval | unstable | best | worst | beats_mean | beats_best | beats_worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m1q_ens5 | cmd | 0.0165155 | 0.020675 | -0.00415947 | [-0.00677807563990319, -0.001886861251959534] | 0 | 0.0103904 | 0.0412005 | True | False | True |
| m1q_ens5 | accuracy | 0.955078 | 0.982812 | -0.0277344 | [-0.042187500000000044, -0.015234375000000022] | 0 | 0.998047 | 0.958984 | False | False | False |
| m1q_ens5 | accuracy_log_auc | 0.967406 | 0.98426 | -0.0168533 | [-0.021366729874449302, -0.01263919889323442] | 0 | 0.994165 | 0.972433 | False | False | False |
| b1q_ens5 | cmd | 2.86518 | 3.24721 | -0.382032 | [-0.3963118309942466, -0.36739621495886193] | 0 | 3.21411 | 3.28881 | True | True | True |
| b1q_ens5 | accuracy | 0.982422 | 0.996484 | -0.0140625 | [-0.025000000000000022, -0.004687499999999956] | 0 | 1 | 0.982422 | False | False | False |
| b1q_ens5 | accuracy_log_auc | 0.976084 | 0.977302 | -0.00121781 | [-0.003878186641577158, 0.0013263312950918189] | 0 | 0.993147 | 0.969641 | False | False | True |

## Paired objective differences

| metric | first | comparator | difference | interval | unstable |
| --- | --- | --- | --- | --- | --- |
| CMD | 0.0165155 | 2.86518 | -2.84866 | [-2.9150520431652187, -2.782447095039445] | 0 |
| Compact accuracy | 0.955078 | 0.982422 | -0.0273438 | [-0.044921875, -0.01171875] | 0 |

## Signed EAP-IG at the compact caps

| cap | first | comparator | difference | interval | unstable |
| --- | --- | --- | --- | --- | --- |
| 116 | 0.798828 | 0.712891 | 0.0859375 | [0.05859375, 0.115234375] | 0 |
| 332 | 0.896484 | 0.992188 | -0.0957031 | [-0.12109375, -0.072265625] | 0 |
| 642 | 0.955078 | 1 | -0.0449219 | [-0.064453125, -0.029296875] | 0 |
| 996 | 0.978516 | 1 | -0.0214844 | [-0.03515625, -0.009765625] | 0 |
| 1638 | 0.992188 | 1 | -0.0078125 | [-0.015625, -0.001953125] | 0 |
| 3541 | 1 | 1 | 0 | [0.0, 0.0] | 0 |

## Rank agreement and overlap

| ensemble | first | second | spearman |
| --- | --- | --- | --- |
| m1q_ens5 | m1q_s42 | m1q_s43 | 0.683113 |
| m1q_ens5 | m1q_s42 | m1q_s44 | 0.646364 |
| m1q_ens5 | m1q_s42 | m1q_s45 | 0.623217 |
| m1q_ens5 | m1q_s42 | m1q_s46 | 0.671866 |
| m1q_ens5 | m1q_s43 | m1q_s44 | 0.68663 |
| m1q_ens5 | m1q_s43 | m1q_s45 | 0.652497 |
| m1q_ens5 | m1q_s43 | m1q_s46 | 0.720647 |
| m1q_ens5 | m1q_s44 | m1q_s45 | 0.626157 |
| m1q_ens5 | m1q_s44 | m1q_s46 | 0.669889 |
| m1q_ens5 | m1q_s45 | m1q_s46 | 0.654273 |
| b1q_ens5 | b1q_s42 | b1q_s43 | 0.286808 |
| b1q_ens5 | b1q_s42 | b1q_s44 | 0.260195 |
| b1q_ens5 | b1q_s42 | b1q_s45 | 0.276583 |
| b1q_ens5 | b1q_s42 | b1q_s46 | 0.294551 |
| b1q_ens5 | b1q_s43 | b1q_s44 | 0.268986 |
| b1q_ens5 | b1q_s43 | b1q_s45 | 0.270072 |
| b1q_ens5 | b1q_s43 | b1q_s46 | 0.269426 |
| b1q_ens5 | b1q_s44 | b1q_s45 | 0.255254 |
| b1q_ens5 | b1q_s44 | b1q_s46 | 0.27023 |
| b1q_ens5 | b1q_s45 | b1q_s46 | 0.266435 |

| ensemble | member | jaccard | top_edge_jaccard |
| --- | --- | --- | --- |
| m1q_ens5 | m1q_s42 | 0.357294 | 0.33195 |
| m1q_ens5 | m1q_s43 | 0.278884 | 0.294355 |
| m1q_ens5 | m1q_s44 | 0.311542 | 0.311542 |
| m1q_ens5 | m1q_s45 | 0.295661 | 0.295661 |
| m1q_ens5 | m1q_s46 | 0.35443 | 0.333333 |
| b1q_ens5 | b1q_s42 | 0.370331 | 0.386609 |
| b1q_ens5 | b1q_s43 | 0.406353 | 0.417219 |
| b1q_ens5 | b1q_s44 | 0.388108 | 0.414097 |
| b1q_ens5 | b1q_s45 | 0.410989 | 0.43785 |
| b1q_ens5 | b1q_s46 | 0.38961 | 0.395652 |

Gate 6B's GPT-2 M1 seed correlations averaged 0.68842. Qwen uses its own edge universe.

## Compute

The saved stages recorded 118,516 root forwards, 477,086 example-forwards, 50,030 updates, and 10367.4 MiB maximum allocated CUDA memory. See compute.csv for per-stage runtimes and peaks.

![cmd_auc](figures/cmd_auc.png)

![cmd_compact](figures/cmd_compact.png)

![compact_fraction](figures/compact_fraction.png)

![faithfulness](figures/faithfulness.png)

![kl_fraction](figures/kl_fraction.png)

![margin_amplification](figures/margin_amplification.png)

![rank_agreement](figures/rank_agreement.png)

![seed_cmd](figures/seed_cmd.png)

## Limitations

The transfer tests one new model on IOI. The Qwen hyperparameters follow GPT-2. The reference uses a fixed attribution ranking and the hypothesis follows the GPT-2 results. The bootstrap conditions on fixed rankings and exact template proportions. Each ensemble requires five training trajectories. Actual capped edge counts may differ and the two model architectures have different edge universes. The experiment measures evaluated behavior on validation. Ground-truth circuit recovery, public-test and private-leaderboard performance remain outside this evaluation.

## Interpretation and recommendation (researcher-written)
