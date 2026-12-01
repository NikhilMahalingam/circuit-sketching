# Gate 6C cross-model transfer

Gate 6B motivated transfer of its five-seed H2 squared-margin ensemble to Qwen2.5-0.5B on official MIB IOI. Registered results are pending. See the [compatibility audit](GATE6C_COMPATIBILITY_AUDIT.md) and [manual runbook](GATE6C_RUNBOOK.md).

The pinned graph has 179,749 eligible edges across 1,033 H2 receiver groups. All 10,000 training examples passed eligibility. The development and confirmation manifests each contain 512 prompts. After exclusions, the confirmation pool contained 5,916 eligible prompts. Both arms share each seed's saved row and sparsity sequence, with the first 200 draws independently reproduced.

The RTX 3060 completed 30 float32 score-only updates with fixed model weights. Official hard-mask checks agreed within 1.91e-6 in IOI margin. The small training run measured 0.993 s/update, and the 50-row pruned-circuit check measured 0.0592 s/example. Peak CUDA allocation was 5,593 MiB, peak reservation 7,596 MiB, and sampled CPU RSS 7,390 MiB across its stages. A separate four-row discovery check reproduced official CPR, CMD and accuracy log-AUC across the complete retention grid and verified finite KL at the primary cap.

The projected campaign cost is approximately 18.0 hours on the RTX 3060 from these bounded rates. The full discovery normalizer D_Q, 50 independent cache checks, and the verified EAP-IG score export are pending manual execution. The 50-row smoke denominator was 10.024446 and serves only as a correctness check. The projection will be updated with actual reference and pilot runtimes.

## Interpretation and recommendation (researcher-written)
