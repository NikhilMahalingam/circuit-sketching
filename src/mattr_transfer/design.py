"""Gate 6C manifests and freeze checks."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.mattr_data_scaling.design import official_rows
from src.mattr_faithful.core import head, source_status
from src.mattr_fidelity_splice.core import check_files, pinned_extra_sources, read
from src.mattr_gate5g_addendum.common import checked_json, freeze_json
from src.mattr_matched_size.design import select_cohort
from src.mattr_optimization.common import ROOT, GRID, provenance, sha, write_json
from .audit import DATA, MODEL, REVISION, inspect
from .model import stream

ARMS = ("m1q", "b1q")
SEEDS = tuple(range(42,47))
REFS = ("eapig_qwen_abs", "eapig_qwen_signed")
MEMBERS = {f"{arm}_ens5":[f"{arm}_s{seed}" for seed in SEEDS] for arm in ARMS}
JOBS = [*MEMBERS, *REFS, *(key for keys in MEMBERS.values() for key in keys)]
TRAIN = "gate6c_training_protocol.json"
CONFIRM = "gate6c_confirmation_protocol.json"


def manifests(out):
    from MIB_circuit_track.dataset import HFEAPDataset
    from transformers import AutoTokenizer
    from src.mattr_compact_validation.design import text_hash
    from src.mattr_faithful.core import DEFAULT as A
    from src.mattr_ensemble.core import DEFAULT as B

    audit = read(out/"compatibility.json")
    assert audit["outcome"] == "discovery_pool_eligible"
    tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    frames = {split:official_rows(HFEAPDataset(DATA,tokenizer,split=split,task="ioi",model_name="qwen2.5"))
              for split in ("train","validation")}
    assert len(frames["train"]) == 10000
    def hashes(frame):
        return {text_hash(s) for col in ("clean_prompt","corrupted_prompt") for s in frame[col]}

    train_seen = hashes(frames["train"])
    dev, dev_eligible, dev_q = select_cohort(frames["validation"],train_seen,set(),seed=5549)
    assert len(dev) == 512
    previous = checked_json(A/"graph_preflight.json")["cohort"]["excluded"]
    prior_sources = {}
    previous_frames = [dev]
    excluded = set(train_seen)
    for record in previous:
        if "historical_full" in record["role"]:
            continue
        path = ROOT/record["path"]
        assert sha(path)==record["sha256"]
        prior_sources[path.relative_to(ROOT).as_posix()] = sha(path)
        frame = pd.read_csv(path,keep_default_na=False)
        if "train" not in record["role"] and "train" not in path.name and "official_filtered_index" in frame:
            previous_frames.append(frame)
        else:
            excluded.update(hashes(frame))
    audit_a = checked_json(A/"gate6a_confirmation_protocol.json")
    audit_b = checked_json(B/"gate6b_protocol.json")
    for path, expected in [(A/"confirmation.csv",audit_a["confirmation_manifest_sha256"]),
                           (B/"cohort.csv",audit_b["artifacts"]["cohort.csv"])]:
        assert sha(path)==expected
        previous_frames.append(pd.read_csv(path,keep_default_na=False))
        prior_sources[path.relative_to(ROOT).as_posix()] = expected
    for frame in previous_frames:
        excluded.update(hashes(frame))
    indices = {int(i) for frame in previous_frames for i in frame.official_filtered_index}
    confirm, eligible, quotas = select_cohort(frames["validation"],excluded,indices,seed=5550)
    for name, frame in (("discovery",frames["train"]),("development",dev),("confirmation",confirm)):
        frame.to_csv(out/f"{name}.csv",index=False)
        frame[["official_filtered_index","clean_sha256","corrupted_sha256","template_id"]].to_csv(
            out/f"{name}_hashes.csv",index=False)
    for seed in SEEDS:
        first = stream(audit["edges"],seed)
        pd.testing.assert_frame_equal(first.iloc[:200],stream(audit["edges"],seed,steps=200))
        first.to_csv(out/f"stream_{seed}.csv",index=False,float_format="%.17g")
    record = dict(development_eligible=len(dev_eligible),confirmation_eligible=len(eligible),development_count=len(dev),
                  confirmation_count=len(confirm),development_quotas=dev_q,confirmation_quotas=quotas,
                  checked_paired_steps=200, prior_sources=prior_sources)
    write_json(out/"cohorts.json",record)
    return record


def protocol(out, live=True):
    p = checked_json(out/TRAIN)
    check_files(p["artifacts"],out)
    if live and (head()!=p["implementation_commit"] or source_status() or provenance()!=p["dependencies"]
                 or pinned_extra_sources()!=p["pinned_extra"]):
        raise ValueError("Frozen commit, source or dependency identity differs")
    return p


def freeze(out):
    if (out/TRAIN).exists():
        return protocol(out)
    if source_status():
        raise ValueError("Commit the implementation before freezing training")
    smoke = read(out/"smoke.json")
    evaluator = read(out/"evaluation_smoke.json")
    target = read(out/"targets.json")
    reference = checked_json(out/"reference_artifact.json")
    reference_config = checked_json(out/"reference_config.json")
    check_files(reference["files"],out)
    assert reference_config["source"]==head()
    assert reference_config["provenance"]==provenance()
    assert reference_config["discovery_sha256"]==sha(out/"discovery.csv")
    assert target["file_sha256"]==sha(out/"targets.npz") and len(target["verified_rows"])==50
    assert evaluator["passed"] and evaluator["weight_sha256"]==smoke["weight_sha256"]
    assert smoke["weight_sha256"]==target["weight_sha256"]==reference["float32_weight_sha256"]
    audit = read(out/"compatibility.json")
    cohort = read(out/"cohorts.json")
    check_files(cohort["prior_sources"])
    budget = read(out/"runtime_projection.json")
    if budget["projected_seconds"]>86400:
        raise ValueError("Estimated workload exceeds 24 hours before registered training")
    names = ["compatibility.json","smoke.json","evaluation_smoke.json","targets.json","targets.npz","cohorts.json",
             "reference_artifact.json","reference_artifact.sha256",
             "runtime_projection.json",*(f"{role}{suffix}.csv" for role in ("discovery","development","confirmation")
                                          for suffix in ("","_hashes")),
             *(f"stream_{seed}.csv" for seed in SEEDS), *reference["files"]]
    p = dict(implementation_commit=head(),dependencies=provenance(),pinned_extra=pinned_extra_sources(),
             artifacts={name:sha(out/name) for name in names},model=MODEL,revision=REVISION,weight_sha256=target["weight_sha256"],
             configuration=audit,cohort=cohort,D_Q=target["D_Q"],seeds=SEEDS,arms=ARMS,steps=5000,batch=20,
             training=dict(dtype="float32",optimizer="Adam",lr=.05,betas=[.9,.999],eps=1e-8,T=.5,gamma=0,
                           mode="iso",masking="sigmoid top-k",stream="isolated official relative uniform k and paired row draws",
                           losses={"m1q":"per-example squared normalized clean-margin mismatch","b1q":"pinned logit difference"}),
             grid=GRID,caps=[116,*audit["proportional_caps"]],primary=audit["primary_cap"],
             reference_rule="lower development CMD, prefer absolute within 1e-8",pilot_rule="finite; final500 < first500; CMD <= 3*reference; correctness; runtime",
             runtime_limit=86400,bootstrap_seed=5649,bootstrap_draws=5000,cmd_margin=.005,
             comparison="paired exact-template prompt bootstrap",jobs=JOBS,hardware=smoke["gpu"])
    freeze_json(out/TRAIN,p)
    return p
