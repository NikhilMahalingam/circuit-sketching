"""Execute Gate 6C stages from the pinned WSL environment."""

import argparse
from pathlib import Path
import subprocess

from src.mattr_faithful.core import head, source_status
from src.mattr_fidelity_splice.core import attempt, check_files, read
from src.mattr_gate5g_addendum.common import checked_json, freeze_json
from src.mattr_optimization.common import ROOT, configure, git, sha, write_json
from .audit import DEFAULT, inspect
from .design import ARMS, SEEDS, JOBS, REFS, TRAIN, CONFIRM, freeze, manifests, protocol


def projection(out, after_pilot=False, approved=False):
    smoke = read(out/"smoke.json")
    stages = {row["stage"]:row for row in smoke["stages"]}
    step = stages["score_only_smoke"]["seconds"]/30
    example = stages["pruned_evaluation_smoke"]["seconds"]/50
    historical = 0.
    if (out/"targets.json").exists():
        historical += sum(s["seconds"] for s in read(out/"targets.json")["stages"])
    else:
        historical += stages["discovery_reference_smoke"]["seconds"] * 200
    if (out/"reference_artifact.json").exists():
        historical += sum(s["seconds"] for s in checked_json(out/"reference_artifact.json")["stages"])
    else:
        # One clean and donor pass plus five interpolation forwards/backwards.
        historical += 10000 * 8 * example
    if after_pilot:
        accounting=read(out/"training/m1q_s42/accounting.json")
        elapsed=sum(s["seconds"] for s in accounting["stages"] if s["stage"]=="train")
        updates=accounting["counts"]["optimizer_updates"]
        if updates >= 100:
            step=elapsed/updates
        dev=read(out/"evaluations/development/m1q_s42/metrics.json")
        example=max(example,sum(s["seconds"] for s in dev["stages"] if s["stage"]=="official_retention_grid")/(512*10))
    seconds=historical + 10*5000*step + 17*16*512*example + 27*stages["model_loading"]["seconds"]
    record=dict(projected_seconds=seconds,training_seconds_per_update=step,
                evaluation_seconds_per_example_per_circuit=example, after_pilot=after_pilot,
                initial_reference_rate_estimated=not (out/"reference_artifact.json").exists(),
                approved=approved,limit_seconds=86400)
    path=out/("pilot_runtime_projection.json" if after_pilot else "runtime_projection.json")
    write_json(path,record)
    if seconds>86400 and (not after_pilot or not approved):
        raise RuntimeError(f"Projected workload {seconds/3600:.2f} h exceeds the 24 h gate")
    return record


def select_reference(out):
    from .jobs import evaluate
    p=protocol(out)
    reports={key:evaluate(out,"development",key) for key in REFS}
    key = REFS[0] if reports[REFS[0]]["cmd"] <= reports[REFS[1]]["cmd"]+1e-8 else REFS[1]
    record=dict(key=key,cmd=reports[key]["cmd"],protocol_sha256=sha(out/TRAIN),
                candidates={name:dict(cmd=result["cmd"],ranking=result["identity"]["ranking_sha256"],
                   completed=sha(out/"evaluations/development"/name/"completed.json")) for name,result in reports.items()})
    path=out/"selected_reference.json"
    if path.exists():
        assert checked_json(path)==record
    else:
        freeze_json(path,record)
    return record


def pilot(out, approved):
    from .jobs import train, evaluate, checked_checkpoint
    from .analysis import pilot_report
    from src.mattr_faithful.decisions import pilot_decision
    protocol(out)
    reference=checked_json(out/"selected_reference.json")
    path=out/"pilot.json"
    if path.exists():
        existing=checked_json(path)
        if not existing["passed"]:
            raise RuntimeError("Frozen pilot stop")
        projection(out,True,approved)
        return existing
    try:
        train(out,"m1q",42,pilot=True)
    except ValueError as exc:
        if "Nonfinite loss" not in str(exc):
            raise
        record=dict(passed=False,decision="stop",failures=["all_5000_losses_finite"],
                    first_500_mean=None,last_500_mean=None,cmd=None,limit=3*reference["cmd"],
                    protocol_sha256=sha(out/TRAIN))
        freeze_json(path,record)
        pilot_report(out,record)
        raise
    metrics=evaluate(out,"development","m1q_s42")
    state=checked_checkpoint(out/"training/m1q_s42/checkpoints/step_005000.pt")
    decision=pilot_decision([line[3] for line in state["train_log"]],metrics["cmd"],reference["cmd"],True)
    passed=decision["decision"]=="continue"
    if passed:
        projection(out,True,approved)
    record=dict(**decision,passed=passed,protocol_sha256=sha(out/TRAIN),
                checkpoint_sha256=sha(out/"training/m1q_s42/checkpoints/step_005000.pt"),
                evaluation_sha256=sha(out/"evaluations/development/m1q_s42/completed.json"))
    freeze_json(path,record)
    if not passed:
        pilot_report(out,record)
        raise RuntimeError("Frozen pilot stop")
    return record


def package(out, dry, commit):
    from .analysis import REPORT
    receipt=checked_json(out/"final_audit.json")
    assert receipt["passed"]
    check_files(receipt["outputs"],out)
    assert receipt["confirmation_sha256"]==sha(out/CONFIRM)
    names=[*receipt["outputs"],TRAIN,"gate6c_training_protocol.sha256",CONFIRM,"gate6c_confirmation_protocol.sha256",
           "final_audit.json","final_audit.sha256","selected_reference.json","selected_reference.sha256",
           "pilot.json","pilot.sha256","reference_config.json","reference_config.sha256","reference_artifact.json",
           "reference_artifact.sha256","ensembles.json","ensembles.sha256","confirmation_hashes.csv"]
    paths = [(out/name).relative_to(ROOT).as_posix() for name in names]
    assert all((ROOT/path).stat().st_size<=5_000_000 for path in paths)
    print("\n".join(paths))
    if not dry:
        staged=set(filter(None,git(ROOT,"diff","--cached","--name-only","-z").decode().split("\0")))
        attributes=(out/".gitattributes").relative_to(ROOT).as_posix()
        assert not staged - set(paths) - {REPORT,attributes}
        (out/".gitattributes").write_text("* -text\n",encoding="utf-8")
        body=(out/REPORT).read_text(encoding="utf-8")
        (ROOT/REPORT).write_text(body.replace("](figures/",f"]({out.relative_to(ROOT).as_posix()}/figures/"),encoding="utf-8")
        subprocess.run(["git","add","-f","--",attributes,*paths,REPORT],cwd=ROOT,check=True)
        subprocess.run(["git","diff","--cached","--stat"],cwd=ROOT,check=True)
        if commit:
            subprocess.run(["git","commit","-m","research: report Gate 6C cross-model transfer"],cwd=ROOT,check=True)
    print("git push -u origin research/mattr-cross-model-transfer")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for name in ("preflight","prepare-reference","freeze-training","select-reference","pilot","train","build-ensembles",
                 "freeze-confirmation","eval-confirm","analyze","audit","package","run-all"):
        opt=sub.add_parser(name)
        opt.add_argument("--out",type=Path,default=DEFAULT)
        opt.add_argument("--dry-run",action="store_true")
        if name in ("pilot","train","run-all"):
            opt.add_argument("--approve-over-24h",action="store_true")
        if name=="prepare-reference":
            opt.add_argument("--i-approve-reference",action="store_true")
        if name=="train":
            opt.add_argument("--arm",choices=ARMS,required=True)
            opt.add_argument("--seed",type=int,choices=SEEDS,required=True)
        if name=="eval-confirm":
            opt.add_argument("--ranking",choices=JOBS)
        if name=="package":
            opt.add_argument("--commit",action="store_true")
    args=parser.parse_args()
    out=args.out.resolve()
    if not out.is_relative_to(DEFAULT.parent) or out==DEFAULT.parent:
        parser.error("--out must be a campaign directory under results/mattr_transfer")
    if args.dry_run and args.stage!="package":
        print(args.stage, out)
        return
    configure()
    from .model import smoke
    from .jobs import bounded_evaluator, train, evaluate, ensembles, freeze_confirmation, prepare_reference, target_cache
    from .analysis import analyze, audit
    if args.dry_run:
        return package(out,True,False)
    with attempt(out,"command_"+args.stage):
        status="failed_or_stopped"
        try:
            if args.stage=="preflight":
                import pytest
                if pytest.main(["-q",str(ROOT/"tests/test_mattr_transfer.py")]):
                    raise RuntimeError("Gate 6C CPU tests failed")
                if (out/TRAIN).exists():
                    protocol(out)
                else:
                    record=inspect(out,True)
                    if record["outcome"]!="discovery_pool_eligible":
                        raise RuntimeError("The official Qwen discovery pool is below 10,000 eligible rows")
                    if not (out/"smoke.json").exists():
                        smoke(out)
                    manifests(out)
                    if not (out/"evaluation_smoke.json").exists():
                        bounded_evaluator(out)
                    projection(out)
                    target_cache(out)
                    projection(out)
            elif args.stage=="prepare-reference":
                prepare_reference(out,args.i_approve_reference)
                projection(out)
            elif args.stage=="freeze-training":
                freeze(out)
            elif args.stage=="select-reference":
                select_reference(out)
            elif args.stage=="pilot":
                pilot(out,args.approve_over_24h)
            elif args.stage=="train":
                projection(out,True,args.approve_over_24h)
                train(out,args.arm,args.seed)
            elif args.stage=="build-ensembles":
                ensembles(out)
            elif args.stage=="freeze-confirmation":
                freeze_confirmation(out)
            elif args.stage=="eval-confirm":
                for key in [args.ranking] if args.ranking else JOBS:
                    evaluate(out,"confirmation",key)
            elif args.stage=="analyze":
                analyze(out)
            elif args.stage=="audit":
                audit(out)
            elif args.stage=="package":
                package(out,False,args.commit)
            else:
                select_reference(out)
                pilot(out,args.approve_over_24h)
                for arm in ARMS:
                    for seed in SEEDS:
                        if (arm,seed)!=("m1q",42):
                            train(out,arm,seed)
                ensembles(out)
                freeze_confirmation(out)
                for key in JOBS:
                    evaluate(out,"confirmation",key)
                analyze(out)
                audit(out)
            status="complete"
        finally:
            write_json(out/f"status_{args.stage}.json",dict(status=status,commit=head(),source_status=source_status(),
                       protocol_sha256=sha(out/TRAIN) if (out/TRAIN).exists() else None))


if __name__=="__main__":
    main()
