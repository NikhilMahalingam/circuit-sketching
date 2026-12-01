# Gate 6C manual WSL runbook

The campaign uses the pinned Gate 6A/B Python environment and its official MIB IOI cache. Keep prior cohort manifests in the shared workspace for exclusion verification. Use an RTX 3060 or a GPU with sufficient memory. Run preflight on the same device used for the registered jobs.

```bash
cd '/mnt/h/GenAI Research/sketch_prune'
git switch research/mattr-cross-model-transfer
source scripts/gate5g/_environment.sh
HF_HUB_OFFLINE=0 "$GATE5G_PYTHON" -c 'from huggingface_hub import snapshot_download; from src.mattr_transfer.audit import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json","*.safetensors","merges.txt"])'
bash scripts/gate6c/00_preflight.sh
```

Manual preflight verifies the graph, paired streams, cohort exclusion and CUDA feasibility, then caches clean and empty margins for all 10,000 discovery prompts. Fifty fresh single-example forwards check both cached references. Read `runtime_projection.json` and `targets.json` under `results/mattr_transfer/gate6c`.

An independently verified public per-edge ranking was unavailable. The optional reference command records its immutable configuration before computing scores using pinned MIB EAP-IG-inputs, edge level, counterfactual patching, five IG steps and batch size 20. It uses the full official discovery pool and the same pinned float32 Qwen model for consistency with Gate 6C.

```bash
bash scripts/gate6c/00_prepare_reference.sh --i-approve-reference
bash scripts/gate6c/01_freeze_training.sh
bash scripts/gate6c/run_all.sh
```

The equivalent individual stages are:

```bash
bash scripts/gate6c/02_select_reference.sh
bash scripts/gate6c/03_pilot.sh
(
  set -e
  for arm in m1q b1q; do
    for seed in 42 43 44 45 46; do
      if [[ "$arm:$seed" != m1q:42 ]]; then
        bash scripts/gate6c/04_train.sh --arm "$arm" --seed "$seed"
      fi
    done
  done
  bash scripts/gate6c/05_build_ensembles.sh
  bash scripts/gate6c/06_freeze_confirmation.sh
  bash scripts/gate6c/07_eval_confirm.sh
  bash scripts/gate6c/08_analyze.sh
  bash scripts/gate6c/09_audit.sh
)
```

Each wrapper accepts `--help` and `--dry-run`. Use `07_eval_confirm.sh --ranking m1q_ens5` for an individual registered ranking. Exact optimizer, score and stream checkpoints resume automatically. For a new campaign, pass the same absolute `--out` under `results/mattr_transfer/` to every command.

For a different GPU, use a new campaign directory and rerun preflight. The freeze records device identity, and registered jobs validate it at startup.

The initial 24-hour threshold stops the campaign before training. If the completed pilot revises the projection above 24 hours and you approve the runtime, rerun `run_all.sh --approve-over-24h`. The standalone pilot and train scripts accept the same flag. The pilot and cached evaluation jobs are verified before reuse. A pilot futility stop writes a report without a confirmation classification.

```bash
bash scripts/gate6c/10_package.sh --dry-run
bash scripts/gate6c/10_package.sh --commit
git push -u origin research/mattr-cross-model-transfer
```
