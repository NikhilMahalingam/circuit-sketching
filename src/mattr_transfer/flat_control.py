"""Paired ordinary-score ablation on the completed Gate 6C Qwen IOI cohort."""
import argparse
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from src.mattr_ensemble.analysis import auc
from src.mattr_ensemble.core import mean_order, ordinal
from src.mattr_faithful.preflight import save_rank
from src.mattr_fidelity_splice.core import attempt, check_files, pinned_extra_sources, read, verified
from src.mattr_fidelity_splice.statistics import official_areas, resamples, weights
from src.mattr_gate5g_addendum.common import checked_json, freeze_json
from src.mattr_optimization.common import ROOT, configure, provenance, sha
from .audit import DEFAULT as BASE
from .design import CONFIRM, TRAIN, SEEDS, protocol
from .jobs import train_trajectory, evaluate_ranking, rank_order, check_rank
from .model import stream

OUT = BASE.parent / "gate6c_flat"
PLAN = OUT / "control.json"
RANKS = OUT / "rankings.json"
SUFFIXES = [f"s{s}" for s in SEEDS] + ["ens5"]
KEYS = ["flat_" + suffix for suffix in SUFFIXES]


def freeze_or_check(path, data):
    if path.exists():
        if checked_json(path) != data:
            raise ValueError(f"Frozen inputs changed at {path}. Preserve this campaign.")
    else:
        freeze_json(path, data)


def source_hashes():
    files = [f for f in (ROOT / "src").rglob("*.py")
             if f.parent.name.startswith("mattr_")]
    return {f.relative_to(ROOT).as_posix(): sha(f) for f in sorted(files)}


def old_eval(key, p, c):
    folder = BASE / "evaluations/confirmation" / key
    ident = dict(training_sha256=sha(BASE/TRAIN), confirmation_sha256=sha(BASE/CONFIRM),
                 cohort_sha256=c["cohort_sha256"], ranking_sha256=c["rankings"][key],
                 key=key, role="confirmation", implementation_commit=p["implementation_commit"],
                 source_status="")
    assert verified(folder, ident) and read(folder/"metrics.json")["identity"] == ident
    return folder


def preflight():
    # Historical provenance belongs to the earlier commit. Lock the new implementation separately.
    p = protocol(BASE, live=False)
    c = checked_json(BASE/CONFIRM)
    audit = checked_json(BASE/"final_audit.json")
    assert audit["passed"] and audit["confirmation_sha256"] == sha(BASE/CONFIRM)
    check_files(audit["outputs"], BASE)
    assert c["training_sha256"] == sha(BASE/TRAIN)
    assert c["cohort_sha256"] == sha(BASE/"confirmation.csv")
    assert c["primary"] == p["primary"] == 642 and c["caps"] == p["caps"]
    assert p["steps"] == 5000 and p["seeds"] == list(SEEDS)
    assert p["configuration"]["edges"] == 179749 and p["D_Q"] > 0
    if provenance() != p["dependencies"] or pinned_extra_sources() != p["pinned_extra"]:
        raise RuntimeError("Use the original Gate 6C WSL environment, GPU and pinned dependencies.")
    for seed in SEEDS:
        plan = pd.read_csv(BASE/f"stream_{seed}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(plan, stream(179749, seed), check_exact=True)
    old = {}
    for suffix in SUFFIXES:
        key = "m1q_" + suffix
        folder = old_eval(key, p, c)
        old[key] = sha(folder/"completed.json")
    record = dict(training_sha256=sha(BASE/TRAIN), confirmation_sha256=sha(BASE/CONFIRM),
                  audit_sha256=sha(BASE/"final_audit.json"), old_evaluations=old,
                  sources=source_hashes(), arm="flat", parameterization="one independent score per edge",
                  objective=p["training"]["losses"]["m1q"], training=p["training"], steps=5000,
                  seeds=list(SEEDS), jobs=KEYS, normalizer=p["D_Q"], primary=c["primary"],
                  comparison="Hierarchical minus ordinary, paired seed mean and mean-rank ensemble",
                  bootstrap_seed=c["bootstrap_seed"], bootstrap_draws=c["bootstrap_draws"])
    if PLAN.exists():
        freeze_or_check(PLAN, record)
    print("Verified Gate 6C inputs, five exact streams, six saved evaluations and runtime.")
    return record


def identity(seed):
    return dict(protocol_sha256=sha(PLAN), arm="flat", seed=seed,
                stream=sha(BASE/f"stream_{seed}.csv"))


def build(p):
    from eap.graph import Graph
    cfg = p["configuration"]
    graph = Graph.from_model(dict(n_layers=cfg["layers"], n_heads=cfg["heads"],
                                  d_model=cfg["hidden"], parallel_attn_mlp=False))
    orders = []
    for seed, key in zip(SEEDS, KEYS[:-1], strict=True):
        folder = OUT/"training"/key
        assert verified(folder, identity(seed))
        check_files(read(folder/"rankings.json"), OUT)
        scores = torch.load(OUT/"rankings"/f"{key}.pt", weights_only=True)
        orders.append(rank_order(graph, scores))
    order = mean_order(orders)
    scores = ordinal(order)
    check_rank(graph, scores, order)
    save_rank(OUT, KEYS[-1], scores)
    freeze_or_check(RANKS, {k: sha(OUT/"rankings"/f"{k}.pt") for k in KEYS})


def eval_id(key, c):
    ranks = checked_json(RANKS)
    assert key in KEYS and ranks[key] == sha(OUT/"rankings"/f"{key}.pt")
    return dict(training_sha256=sha(PLAN), confirmation_sha256=sha(BASE/CONFIRM),
                key=key, ranking_sha256=ranks[key], cohort_sha256=c["cohort_sha256"],
                role="confirmation")


def replay(folder, cap, w, anchors):
    rec = read(folder/"metrics.json")
    with np.load(folder/"vectors.npz", allow_pickle=False) as f:
        clean, empty = f["clean"].astype(float), f["empty"].astype(float)
        margins = f["grid_margins"].astype(float)
        acc = (f[f"cap_{cap}_margin"] > 0).astype(float)
        kl = f[f"cap_{cap}_kl"].astype(float)
    for a, b in zip(anchors, (clean, empty)):
        np.testing.assert_array_equal(a, b)
    compact = next(r for r in rec["points"] if r["selection"] == "cap" and r["target"] == cap)
    assert compact["actual_edges"] <= cap and not rec["counts"]["optimizer_updates"]
    cpr, cmd = official_areas(margins @ w.T, w @ clean, w @ empty)
    result = dict(cmd=cmd, cpr=cpr, accuracy=w @ acc, kl=w @ kl,
                  accuracy_log_auc=auc((margins > 0) @ w.T))
    for metric, values in result.items():
        assert np.isfinite(values).all()
        expected = compact[metric] if metric in ("accuracy", "kl") else rec[metric]
        np.testing.assert_allclose(values[0], expected, atol=2e-6, rtol=2e-6)
    return result, (clean, empty), compact["actual_edges"], rec


def analyze(p, c):
    w = bootstrap(c)
    rows, curves, contrasts, anchors = [], [], [], ()
    for arm in ("m1q", "flat"):
        for suffix in SUFFIXES:
            key = arm + "_" + suffix
            if arm == "m1q":
                folder = old_eval(key, p, c)
            else:
                folder = OUT/"evaluations/confirmation"/key
                assert verified(folder, eval_id(key, c))
            vals, anchors, edges, rec = replay(folder, c["primary"], w, anchors)
            assert rec["weight_sha256"] == p["weight_sha256"]
            rows.append(dict(key=key, actual_edges=edges, **{k:v[0] for k,v in vals.items()}))
            curves.extend(dict(key=key, **r) for r in rec["points"])
            for metric, x in vals.items():
                contrasts.append((arm, suffix, metric, x))
    pairs = compare(contrasts)
    for name, records in [("metrics", rows), ("curves", curves), ("paired", pairs)]:
        pd.DataFrame(records).to_csv(OUT/f"{name}.csv", index=False)
    costs = [pd.read_csv(f).assign(job=f.parent.parent.name, attempt=f.parent.name)
             for f in sorted((OUT/"attempts").glob("*/*/compute_accounting.csv")) if f.stat().st_size > 3]
    pd.concat(costs).to_csv(OUT/"compute.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(pairs).query("comparison in ['seed_mean','ens5']").to_string(index=False))
    print("Hierarchical minus ordinary. Negative favors hierarchy for CMD and KL.")
    print("Prompt intervals condition on fixed rankings. Gate 6C confirmation prompts were reused.")
    print("Results:", OUT)


def bootstrap(c):
    frame = pd.read_csv(BASE/"confirmation_hashes.csv")
    assert len(frame) == 512
    ii = resamples(frame.template_id, draws=c["bootstrap_draws"], seed=c["bootstrap_seed"])
    return np.vstack([np.full(len(frame), 1/len(frame)), weights(ii, len(frame))])


def compare(records):
    data = {(arm, suffix, metric): x for arm, suffix, metric, x in records}
    rows = []
    for metric in sorted({r[2] for r in records}):
        for suffix in SUFFIXES + ["seed_mean"]:
            members = SUFFIXES[:-1] if suffix == "seed_mean" else [suffix]
            h, f = [np.mean([data[arm, s, metric] for s in members], axis=0)
                    for arm in ("m1q", "flat")]
            diff = h - f
            lo, hi = np.quantile(diff[1:], [.025, .975])
            rows.append(dict(comparison=suffix, metric=metric, hierarchy=h[0], ordinary=f[0],
                             difference=diff[0], low95=lo, high95=hi))
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for protocol checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check inputs without training")
    parser.add_argument("--worker", choices=KEYS[:-1]+["build", "analyze"]+["eval_"+k for k in KEYS],
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    configure()
    if args.check:
        preflight()
        c = checked_json(BASE/CONFIRM)
        w = bootstrap(c)
        anchors = ()
        for suffix in SUFFIXES:
            result, anchors, edges, _ = replay(BASE/"evaluations/confirmation"/("m1q_"+suffix),
                                                c["primary"], w, anchors)
            print(suffix, "edges", edges, "CMD", result["cmd"][0], "accuracy", result["accuracy"][0])
        return
    if not args.worker:
        OUT.mkdir(parents=True, exist_ok=True)
        with attempt(OUT, "campaign"):
            freeze_or_check(PLAN, preflight())
            stages = KEYS[:-1]+["build"]+["eval_"+k for k in KEYS]+["analyze"]
            for i, stage in enumerate(stages, 1):
                print(f"[{i}/{len(stages)}] {stage}", flush=True)
                subprocess.run([sys.executable, "-u", "-m", "src.mattr_transfer.flat_control",
                                "--worker", stage], cwd=ROOT, check=True)
        return
    plan = checked_json(PLAN)
    assert plan["sources"] == source_hashes()
    assert plan["training_sha256"] == sha(BASE/TRAIN) and plan["confirmation_sha256"] == sha(BASE/CONFIRM)
    p, c = protocol(BASE, live=False), checked_json(BASE/CONFIRM)
    if args.worker in KEYS[:-1]:
        seed = int(args.worker.split("_s")[1])
        train_trajectory(BASE, OUT, p, "flat", seed, identity(seed))
    elif args.worker == "build":
        build(p)
    elif args.worker == "analyze":
        analyze(p, c)
    else:
        key = args.worker.removeprefix("eval_")
        evaluate_ranking(BASE, OUT, p, "confirmation", key, eval_id(key, c))


if __name__ == "__main__":
    main()
