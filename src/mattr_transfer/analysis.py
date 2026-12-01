"""Gate 6C paired inference and descriptive reports from saved vectors."""

from itertools import combinations
from hashlib import sha256

import numpy as np
import pandas as pd
import torch

from src.mattr_ensemble.analysis import auc, classify, paired
from src.mattr_faithful.decisions import relative_difference
from src.mattr_fidelity_splice.analysis import table
from src.mattr_fidelity_splice.core import read, verified
from src.mattr_fidelity_splice.statistics import official_areas, resamples, weights
from src.mattr_gate5g_addendum.common import checked_json, freeze_json
from src.mattr_matched_size.topology import digest
from src.mattr_optimization.common import GRID, sha, write_json
from .design import MEMBERS, REFS, JOBS, TRAIN, CONFIRM, protocol
from .jobs import eval_identity, rank_order

REPORT="GATE6C_TRANSFER_REPORT.md"
TITLE="Qwen2.5-0.5B · MIB IOI"
EMPTY="## Interpretation and recommendation (researcher-written)"


def pilot_report(out, record):
    path=out/REPORT
    path.write_text(f"# Gate 6C pilot stop\n\nThe registered pilot stopped. No confirmation classification was assigned.\n\n"
                    f"Failed checks {record['failures']}. First- and last-500 mean losses {record['first_500_mean']} "
                    f"and {record['last_500_mean']}. Development CMD {record['cmd']} and limit {record['limit']}.\n\n{EMPTY}\n",
                    encoding="utf-8")


def statistics(out):
    from eap.graph import Graph
    from src.mattr_faithful import evaluate as evaluator
    from unittest.mock import patch
    p=protocol(out,live=False)
    c=checked_json(out/CONFIRM)
    assert c["jobs"]==JOBS and c["training_sha256"]==sha(out/TRAIN)
    frame=pd.read_csv(out/"confirmation_hashes.csv")
    ii=resamples(frame.template_id,draws=c["bootstrap_draws"],seed=c["bootstrap_seed"])
    w=weights(ii,len(frame))
    cfg=p["configuration"]
    graph=Graph.from_model(dict(n_layers=cfg["layers"],n_heads=cfg["heads"],d_model=cfg["hidden"],parallel_attn_mlp=False))
    real=graph.real_edge_mask.bool()
    points, metrics, draws, ranks, masks = [], [], {}, {}, {}
    anchors=None
    from .model import groups
    group_ids=groups(graph)
    for key in JOBS:
        folder=out/"evaluations/confirmation"/key
        ident=eval_identity(out,p,"confirmation",key)
        assert verified(folder,ident)
        rec=read(folder/"metrics.json")
        assert rec["identity"]==ident and rec["weight_sha256"]==p["weight_sha256"]
        assert rec["counts"]["optimizer_updates"]==rec["counts"]["backward_calls"]==0
        scores=torch.load(out/"rankings"/f"{key}.pt",weights_only=True)
        ranks[key]=rank_order(graph,scores)
        graph.scores[real]=scores
        with np.load(folder/"vectors.npz",allow_pickle=False) as f:
            arrays={name:f[name] for name in f.files}
        clean, empty=(arrays[field].astype(float) for field in ("clean","empty"))
        if anchors is None:
            anchors=clean, empty
        np.testing.assert_array_equal(anchors,(clean,empty))
        margin=arrays["grid_margins"].astype(float)
        point=official_areas(margin.mean(1),clean.mean(),empty.mean())
        np.testing.assert_allclose(point,[rec["cpr"],rec["cmd"]],atol=2e-6,rtol=2e-6)
        _, cmd=official_areas(margin@w.T,w@clean,w@empty)
        ac=margin>0
        np.testing.assert_allclose(auc(ac.mean(1)),rec["accuracy_log_auc"],atol=2e-7)
        draws[key]=dict(cmd=cmd,accuracy_log_auc=auc(ac@w.T), caps={})
        assert len(rec["points"])==len(GRID)+len(c["caps"])
        for row in rec["points"]:
            target=row["target"]
            if row["selection"]=="cap":
                with patch.object(evaluator,"N",len(graph.edges)):
                    n,mask=evaluator.capped(graph,target,False)
                assert n==row["nominal_edges"]
                acc=arrays[f"cap_{target}_correct"]
                np.testing.assert_array_equal(acc,arrays[f"cap_{target}_margin"]>0)
                np.testing.assert_allclose(acc.mean(),row["accuracy"],atol=1e-8)
                draws[key]["caps"][target]=(row["accuracy"],w@acc)
                if target==c["primary"]:
                    masks[key]=mask
            else:
                assert row["nominal_edges"]==int(target*len(graph.edges))
                mask=evaluator.mask_at(graph,row["nominal_edges"],False)
            assert int(mask.sum())==row["actual_edges"] and digest(mask)==row["mask_sha256"]
            np.testing.assert_allclose(arrays[f"{row['selection']}_{target}_kl"].mean(),row["kl"],atol=1e-8)
            points.append(dict(key=key, fraction=row["actual_edges"]/len(graph.edges),**row))
        np.testing.assert_allclose(sum(row.get("cmd_contribution",0) for row in rec["points"]), rec["cmd"],atol=1e-10)
        metrics.append(dict(key=key,seconds=rec["seconds"],**{field:rec[field] for field in ("cmd","cpr","accuracy_log_auc")}))
    m=pd.DataFrame(metrics).set_index("key")
    f=pd.DataFrame(points)
    primary=f[(f.selection=="cap")&(f.target==c["primary"])].set_index("key")
    ensemble="m1q_ens5"

    def comparison(keys, metric, cap=None, selected=ensemble):
        if cap is None:
            return paired(m.loc[selected,metric],m.loc[keys,metric].to_numpy(),draws[selected][metric],
                          [draws[key][metric] for key in keys])
        a, boot=draws[selected]["caps"][cap]
        pairs=[draws[key]["caps"][cap] for key in keys]
        return paired(a,[x[0] for x in pairs],boot,[x[1] for x in pairs])

    cmd=comparison([c["reference"]],"cmd")
    acc=comparison([c["reference"]],"accuracy",c["primary"])
    upper,lower=cmd["interval"][1],acc["interval"][0]
    valid=upper is not None and lower is not None
    label=classify(upper if valid else np.nan,lower if valid else np.nan,valid)
    if label=="Two-goal success":
        label="Transferred two-goal success"
    decision=dict(classification=label,cmd=cmd,accuracy=acc,relative_cmd=relative_difference(cmd["difference"],cmd["comparator"]),
                  margin_percent=relative_difference(c["cmd_margin"],cmd["comparator"]),
                  cmd_superior=bool(valid and upper<0),cmd_noninferior=bool(valid and upper<c["cmd_margin"]),
                  compact_superior=bool(valid and lower>0))
    seeds=[]
    for parent, children in MEMBERS.items():
        for metric in ("cmd","accuracy","accuracy_log_auc"):
            values=(primary if metric=="accuracy" else m).loc[children,metric]
            best, worst=(values.min(),values.max()) if metric=="cmd" else (values.max(),values.min())
            cmp=comparison(children,metric,cap=c["primary"] if metric=="accuracy" else None,selected=parent)
            fn=np.less if metric=="cmd" else np.greater
            seeds.append(dict(ensemble=parent,metric=metric,**cmp,best=best,worst=worst,
                              beats_mean=bool(fn(cmp["first"],cmp["comparator"])),
                              beats_best=bool(fn(cmp["first"],best)),beats_worst=bool(fn(cmp["first"],worst))))
    signed=[dict(cap=cap,**comparison([REFS[1]],"accuracy",cap)) for cap in c["caps"]]
    objective=[dict(metric="CMD",**comparison(["b1q_ens5"],"cmd")),
               dict(metric="Compact accuracy",**comparison(["b1q_ens5"],"accuracy",c["primary"]))]
    stability, overlap=[], []
    for parent, children in MEMBERS.items():
        for first, second in combinations(children,2):
            rho=np.corrcoef(np.argsort(ranks[first]),np.argsort(ranks[second]))[0,1]
            stability.append(dict(ensemble=parent,first=first,second=second,spearman=rho))
        for child in children:
            a,b=masks[parent],masks[child]
            top_a,top_b=[set(ranks[name][:c["primary"]]) for name in (parent,child)]
            union=(a|b).sum()
            overlap.append(dict(ensemble=parent,member=child,jaccard=float((a&b).sum()/union) if union else 1.,
                                top_edge_jaccard=len(top_a&top_b)/len(top_a|top_b)))
    group_rows=[dict(key=key,group=int(g),edges=int(n)) for key,mask in masks.items()
                for g,n in zip(*np.unique(group_ids[mask],return_counts=True),strict=True)]
    return decision,ii,dict(metrics=m.reset_index(),faithfulness=f,primary=primary.reset_index(),
                           ensemble_seed=pd.DataFrame(seeds),signed_caps=pd.DataFrame(signed),objective=pd.DataFrame(objective),
                           stability=pd.DataFrame(stability),overlap=pd.DataFrame(overlap),destination_groups=pd.DataFrame(group_rows))


def figures(out,tables):
    import matplotlib.pyplot as plt
    path=out/"figures"
    path.mkdir(exist_ok=True)
    m,f=tables["metrics"],tables["faithfulness"]
    for name,frame,x,y in [
        ("cmd_compact",tables["primary"].merge(m,on="key"),"cmd","accuracy"),
        ("cmd_auc",m,"cmd","accuracy_log_auc"),
        ("seed_cmd",m,"key","cmd"),
        ("faithfulness",f.query("selection=='grid'"),"target","faithfulness"),
        ("compact_fraction",f.query("selection=='cap'"),"fraction","accuracy"),
        ("kl_fraction",f.query("selection=='grid'"),"fraction","kl"),
        ("margin_amplification",f.query("selection=='grid'"),"fraction","amplification_median"),
        ("rank_agreement",tables["stability"].assign(pair=np.tile(np.arange(1,11),2)),"pair","spearman"),
    ]:
        fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
        if name in ("cmd_compact","cmd_auc"):
            for row in frame.itertuples():
                a,b=getattr(row,x),getattr(row,y)
                ax.scatter(a,b)
                ax.annotate(row.key,(a,b),fontsize=7,xytext=(3,2),textcoords="offset points")
            ax.set_xscale("symlog",linthresh=.005)
        elif name=="seed_cmd":
            ax.bar(frame[x],frame[y])
            ax.tick_params(axis="x",labelrotation=60)
        else:
            column="ensemble" if name=="rank_agreement" else "key"
            if column=="key":
                frame=frame[frame.key.isin([*MEMBERS,*REFS])]
            for key,rows in frame.groupby(column):
                rows=rows.sort_values(x)
                ax.plot(rows[x],rows[y],"o-",label=key)
            ax.legend(fontsize=7)
            if x in ("fraction","target"):
                ax.set_xscale("symlog",linthresh=.0005)
        ax.set(title=TITLE,xlabel=x.replace("_"," "),ylabel=y.replace("_"," "))
        fig.savefig(path/f"{name}.png",dpi=150)
        plt.close(fig)


def analyze(out):
    if (out/"pilot.json").exists() and not checked_json(out/"pilot.json")["passed"]:
        pilot_report(out,checked_json(out/"pilot.json"))
        return
    if (out/"final_audit.json").exists():
        from src.mattr_fidelity_splice.core import check_files
        check_files(checked_json(out/"final_audit.json")["outputs"],out)
        return
    try:
        d,indices,tables=statistics(out)
    except (AssertionError,ValueError,FileNotFoundError) as err:
        write_json(out/"decision.json",dict(classification="Invalid",error=str(err)))
        raise
    np.save(out/"bootstrap_indices.npy",indices,allow_pickle=False)
    p=protocol(out,live=False)
    c=checked_json(out/CONFIRM)
    rows=[]
    for path in sorted((out/"attempts").glob("*/*/attempt.json")):
        rec=read(path)
        file=path.parent/"compute_accounting.csv"
        if file.exists() and file.stat().st_size>3:
            rows.append(pd.read_csv(file).assign(job=rec["key"],attempt=path.parent.name,
                                                attempt_seconds=rec["seconds"],status=rec["status"]))
    cost=pd.concat(rows,ignore_index=True)
    tables["compute"]=cost
    for key,frame in tables.items():
        frame.to_csv(out/f"{key}.csv",index=False)
    write_json(out/"decision.json",d)
    figures(out,tables)
    target,reference,pilot=[read(out/f"{name}.json") for name in ("targets","selected_reference","pilot")]
    text=["# Gate 6C cross-model transfer",
          f"Gate 6B motivated this {TITLE} transfer. Classification **{d['classification']}**.",
          "[Compatibility audit](../../../GATE6C_COMPATIBILITY_AUDIT.md)",
          f"Model revision `{p['revision']}`. {p['configuration']['edges']:,} real edges. "
          f"Primary compact cap {c['primary']}. Discovery D_Q {target['D_Q']:.9g}, verified with {len(target['verified_rows'])} independent rows. "
          f"Maximum clean and patched errors {target['max_clean_error']:.3g} and {target['max_empty_error']:.3g}.",
          f"Training protocol `{sha(out/TRAIN)}`. Confirmation protocol `{sha(out/CONFIRM)}`. "
          f"Frozen reference {reference['key']}, chosen by development CMD from {reference['candidates']}. "
          f"Pilot CMD {pilot['cmd']:.6g}, continuation {pilot['passed']}. "
          f"The confirmation cohort used {p['cohort']['confirmation_count']} of {p['cohort']['confirmation_eligible']} eligible rows.",
          "Ten H2 trajectories used paired rows and uniform relative k, 5,000 updates, float32, Adam at 0.05, sigmoid top-k, and gamma 0. "
          "Both ensembles average five ordinal rankings and break ties by canonical edge index.",
          f"CMD point and interval {d['cmd']}. Relative CMD change {d['relative_cmd']}%. Non-inferiority: {d['cmd_noninferior']}. "
          f"Superiority (interval below zero): {d['cmd_superior']}. The +0.005 margin is {d['margin_percent']}% of reference CMD.",
          f"Capped accuracy point and interval {d['accuracy']}. Primary-cap KL and agreement are listed with the other compact results.",
          "## Official full-grid metrics",table(tables["metrics"]),
          "## Primary compact budget",table(tables["primary"][["key","actual_edges","accuracy","kl","sign_agreement","top1_agreement"]]),
          "## Ensemble compared with its constituent seeds",table(tables["ensemble_seed"]),
          "## Paired objective differences",table(tables["objective"]),
          "## Signed EAP-IG at the compact caps",table(tables["signed_caps"]),
          "## Rank agreement and overlap",table(tables["stability"]),table(tables["overlap"]),
          "Gate 6B's GPT-2 M1 seed correlations averaged 0.68842. Qwen uses its own edge universe.",
          f"## Compute\n\nThe saved stages recorded {cost.forward_batches.sum():,} root forwards, "
          f"{cost.example_forwards.sum():,} example-forwards, {cost.optimizer_updates.sum():,} updates, "
          f"and {cost.peak_allocated_mib.max():.1f} MiB maximum allocated CUDA memory. See compute.csv for per-stage runtimes and peaks.",
          *(f"![{x.stem}](figures/{x.name})" for x in sorted((out/"figures").glob("*.png"))),
          "## Limitations",
          "The transfer tests one new model on IOI. The Qwen hyperparameters follow GPT-2. The reference uses a fixed attribution ranking and the hypothesis follows the GPT-2 results. "
          "The bootstrap conditions on fixed rankings and exact template proportions. Each ensemble requires five training trajectories. "
          "Actual capped edge counts may differ and the two model architectures have different edge universes. The experiment measures evaluated behavior on validation. Ground-truth circuit recovery, public-test and private-leaderboard performance remain outside this evaluation.",
          EMPTY]
    (out/REPORT).write_text("\n\n".join(text)+"\n",encoding="utf-8")


def audit(out):
    p=protocol(out,live=False)
    c=checked_json(out/CONFIRM)
    result,ii,tables=statistics(out)
    assert result==read(out/"decision.json") and result["classification"]!="Invalid"
    np.testing.assert_array_equal(ii,np.load(out/"bootstrap_indices.npy",allow_pickle=False))
    a=pd.read_csv(out/"development_hashes.csv")
    b=pd.read_csv(out/"confirmation_hashes.csv")
    train=pd.read_csv(out/"discovery_hashes.csv")
    hashes=lambda f: set(f.clean_sha256)|set(f.corrupted_sha256)
    assert not hashes(b)&(hashes(a)|hashes(train)) and not set(b.official_filtered_index)&set(a.official_filtered_index)
    from src.mattr_fidelity_splice.core import check_files
    check_files(p["cohort"]["prior_sources"])
    for key in JOBS:
        if key in MEMBERS or key in REFS:
            continue
        from .jobs import training_identity, checked_checkpoint
        arm,seed=key.split("_s")
        ident=training_identity(out,p,arm,int(seed))
        folder=out/"training"/key
        assert verified(folder,ident)
        accounting=read(folder/"accounting.json")
        assert accounting["weight_sha256"]==p["weight_sha256"]
        plan=pd.read_csv(out/f"stream_{seed}.csv",float_precision="round_trip")
        for step in (1000,5000):
            file=folder/"checkpoints"/f"step_{step:06d}.pt"
            assert sha(file)==read(folder/"rankings.json")[file.relative_to(out).as_posix()]
            checkpoint=checked_checkpoint(file,ident)
            assert checkpoint["completed"]==step
            prefix=plan.iloc[:step].to_csv(index=False,float_format="%.17g").encode()
            assert checkpoint["stream_prefix_hash"]==sha256(prefix).hexdigest()
            np.testing.assert_array_equal(np.asarray(checkpoint["train_log"])[:,1],plan.k.iloc[:step])
    for path in (out/"attempts").glob("eval_confirmation_*/*/configuration.json"):
        assert path.stat().st_mtime_ns >= (out/CONFIRM).stat().st_mtime_ns
    for name,frame in tables.items():
        assert (out/f"{name}.csv").read_text(encoding="utf-8")==frame.to_csv(index=False)
    files=[out/f"{key}.csv" for key in (*tables,"compute")]+[out/REPORT,out/"decision.json",*sorted((out/"figures").glob("*.png"))]
    assert len(list((out/"figures").glob("*.png")))==8
    record=dict(passed=True,classification=result["classification"],confirmation_sha256=sha(out/CONFIRM),
                outputs={path.relative_to(out).as_posix():sha(path) for path in files})
    file=out/"final_audit.json"
    if file.exists():
        assert checked_json(file)==record
    else:
        freeze_json(file,record)
