"""Manual Gate 6C training, attribution and evaluation jobs."""

from functools import partial
from hashlib import sha256
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.mattr_data_scaling.core import close_meter, configure_runtime
from src.mattr_data_scaling.training import checked_checkpoint, learn
from src.mattr_ensemble.core import mean_order, ordinal
from src.mattr_ensemble.evaluation import captured_ranking
from src.mattr_faithful.core import head, source_status
from src.mattr_faithful.preflight import save_rank
from src.mattr_faithful.training import with_logits
from src.mattr_fidelity_splice.core import ArrayCache, attempt, check_files, marker, read, verified
from src.mattr_fidelity_splice.inference import Engine, clean_reference, model_identity, position_identity
from src.mattr_gate5g_addendum.common import checked_json, freeze_json
from src.mattr_hierarchy.adapter import Hierarchy
from src.mattr_hierarchy.runner import weight_hash
from src.mattr_optimization.common import GRID, sha, write_json
from src.mattr_optimization.gate1 import LiveAccounting
from .audit import DATA
from .design import ARMS, SEEDS, REFS, MEMBERS, JOBS, TRAIN, CONFIRM, protocol
from .model import groups, load, official_training, references


def run_ranking(engine, refs, empty, scores, meter, caps):
    from src.mattr_faithful import evaluate as gate6a_eval

    edges = len(engine.graph.edges)
    def assign(graph, values):
        assert values.shape == (edges,) and torch.isfinite(values).all()
        graph.scores.fill_(-torch.inf)
        graph.scores[graph.real_edge_mask.bool()] = values.cpu()
    with patch.object(gate6a_eval,"N",edges), patch.object(gate6a_eval,"CAPS",caps), \
         patch.object(gate6a_eval,"assign_scores",assign):
        return captured_ranking(engine,refs,empty,scores,meter)


def dataset(model, frame, split):
    from MIB_circuit_track.dataset import HFEAPDataset
    ds = HFEAPDataset(DATA,model.tokenizer,split=split,task="ioi",model_name="qwen2.5")
    ds.dataset = ds.dataset.select(frame.official_filtered_index.astype(int).tolist())
    for i, row in enumerate(frame.itertuples()):
        assert ds[i] == (row.clean_prompt,row.corrupted_prompt,[row.correct_token,row.incorrect_token])
    return ds


def bounded_evaluator(out):
    """Exercise all registered evaluation points on four excluded discovery rows."""
    configure_runtime()
    from transformer_lens import HookedTransformer
    from eap.graph import Graph
    from src.mattr_fidelity_splice.statistics import official_areas
    from src.mattr_ensemble.analysis import auc
    audit=read(out/"compatibility.json")
    smoke=read(out/"smoke.json")
    frame=pd.read_csv(out/"discovery.csv",keep_default_na=False).iloc[:4].reset_index(drop=True)
    hashes=lambda rows: set(rows.clean_sha256)|set(rows.corrupted_sha256)
    assert all(not hashes(frame)&hashes(pd.read_csv(out/f"{name}_hashes.csv"))
               for name in ("development","confirmation"))
    with attempt(out,"bounded_evaluator") as work:
        meter=LiveAccounting(work)
        try:
            with meter.stage("model_loading"):
                model=meter.attach(load(HookedTransformer.from_pretrained))
                before=weight_hash(model)
                assert before==smoke["weight_sha256"]
                ds=dataset(model,frame,"train")
                graph=Graph.from_model(model)
            with meter.stage("references"),torch.no_grad():
                context=dict(role="discovery_eval_smoke",model=model_identity(model),
                             rows=frame.official_filtered_index.tolist(),discovery_sha256=sha(out/"discovery.csv"))
                cache=ArrayCache(work/"cache",context)
                ref=clean_reference(model,ds,frame,cache,batch=20,validate=False)
                engine=Engine(model,graph,ds,frame,ref,cache,20)
                graph.apply_topn(0,False,prune=True)
                empty=engine.current()
                refs=dict(baseline=torch.from_numpy(ref["margin"]).mean().item(),
                          corrupted=torch.from_numpy(empty["margin"]).mean().item())
            shuffled=torch.randperm(audit["edges"],generator=torch.Generator().manual_seed(614))
            scores=ordinal(shuffled.numpy())
            caps=[116,*audit["proportional_caps"]]
            result,arrays=run_ranking(engine,refs,empty,scores,meter,caps)
            margins=arrays["grid_margins"].astype(float)
            point=official_areas(margins.mean(1),arrays["clean"].astype(float).mean(),arrays["empty"].astype(float).mean())
            np.testing.assert_allclose(point,[result["cpr"],result["cmd"]],atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(auc((margins>0).mean(1)),result["accuracy_log_auc"],atol=2e-7)
            assert np.isfinite(arrays[f"cap_{audit['primary_cap']}_kl"]).all()
            assert before==weight_hash(model)
            write_json(out/"evaluation_smoke.json",dict(passed=True,rows=frame.official_filtered_index.tolist(),
                       prompt_hashes=sorted(hashes(frame)),weight_sha256=before,counts=meter.counts,stages=meter.rows,
                       official_grid_points=len(GRID),caps=caps))
        finally:
            close_meter(meter)


def rank_order(graph, scores, absolute=False):
    mask = graph.real_edge_mask.flatten().bool()
    indices = torch.full((mask.numel(),),-1,dtype=torch.long)
    indices[mask] = torch.arange(int(mask.sum()))
    matrix = torch.full((mask.numel(),),-torch.inf)
    matrix[mask] = scores.abs() if absolute else scores
    return indices[torch.argsort(matrix,descending=True)[:len(scores)]].numpy()


def check_rank(graph, scores, expected):
    assert scores.min() == 1 and scores.max() == len(scores) and scores.unique().numel() == len(scores)
    assert np.array_equal(mean_order([expected]),expected)
    real = graph.real_edge_mask.bool()
    for n in np.random.default_rng(615).choice(np.arange(1,len(scores)),20,replace=False):
        graph.scores[real] = scores
        graph.apply_topn(int(n),False,level="edge",prune=False)
        selected = graph.in_graph[real].clone()
        assert set(selected.nonzero().flatten().tolist()) == set(expected[:n])
        graph.apply_topn(int(n),False,level="edge",prune=True)
        signed = graph.in_graph.clone()
        graph.apply_topn(int(n),True,level="edge",prune=True)
        assert torch.equal(signed,graph.in_graph)


def target_cache(out):
    configure_runtime()
    from transformer_lens import HookedTransformer
    from eap.graph import Graph
    folder = out/"target_receipt"
    folder.mkdir(exist_ok=True)
    smoke = read(out/"smoke.json")
    ident = dict(discovery=sha(out/"discovery.csv"), weight=smoke["weight_sha256"], commit=head())
    if verified(folder,ident):
        assert sha(out/"targets.npz")==read(out/"targets.json")["file_sha256"]
        return
    frame = pd.read_csv(out/"discovery.csv",keep_default_na=False)
    with attempt(out,"discovery_targets") as work:
        meter = LiveAccounting(work)
        try:
            with meter.stage("model_loading"):
                model = meter.attach(load(HookedTransformer.from_pretrained))
                before=weight_hash(model)
                assert before == smoke["weight_sha256"]
                graph = Graph.from_model(model)
            with meter.stage("full_pool_targets"):
                full, empty, d = references(model,dataset(model,frame,"train"),graph)
            rows = np.random.default_rng(613).choice(len(frame),50,replace=False)
            with meter.stage("independent_targets"):
                f, e, _ = references(model,dataset(model,frame.iloc[rows].reset_index(drop=True),"train"),graph,batch=1)
                np.testing.assert_allclose(full[rows].numpy(),f.numpy(),rtol=1e-5,atol=5e-5)
                np.testing.assert_allclose(empty[rows].numpy(),e.numpy(),rtol=1e-5,atol=5e-5)
            assert before == weight_hash(model)
            np.savez_compressed(out/"targets.npz",full=full.numpy(),empty=empty.numpy())
            record = dict(D_Q=d, weight_sha256=before, verified_rows=rows.tolist(),
                          max_clean_error=float((full[rows]-f).abs().max()), max_empty_error=float((empty[rows]-e).abs().max()),
                          file_sha256=sha(out/"targets.npz"), counts=meter.counts, stages=meter.rows)
            write_json(out/"targets.json",record)
            write_json(folder/"metadata.json",record)
            marker(folder,ident,[folder/"metadata.json"])
        finally:
            close_meter(meter)


def prepare_reference(out, approved):
    if not approved:
        raise ValueError("Explicit --i-approve-reference required")
    if source_status():
        raise ValueError("Commit the reference implementation source first")
    configure_runtime()
    from transformer_lens import HookedTransformer
    from eap.graph import Graph
    from eap.attribute import attribute
    from MIB_circuit_track.metrics import get_metric
    from .audit import MODEL,REVISION
    from src.mattr_optimization.common import provenance
    from src.mattr_fidelity_splice.core import pinned_extra_sources
    frame = pd.read_csv(out/"discovery.csv",keep_default_na=False)
    smoke = read(out/"smoke.json")
    assert len(frame)==10000
    config = dict(model=MODEL,revision=REVISION, method="EAP-IG-inputs", level="edge", intervention="patching",
                  split="full official train", batch=20, ig_steps=5, precision="float32",
                  precision_note="Call pinned official attribute with the Gate 6C float32 model",
                  discovery_sha256=sha(out/"discovery.csv"), provenance=provenance(),
                  pinned_extra=pinned_extra_sources(), source=head())
    frozen = out/"reference_config.json"
    if frozen.exists():
        assert checked_json(frozen)==config
    else:
        freeze_json(frozen,config)
    done = out/"reference_artifact.json"
    if done.exists():
        check_files(checked_json(done)["files"],out)
        return
    with attempt(out,"attribute_qwen") as work:
        meter = LiveAccounting(work)
        try:
            with meter.stage("model_loading"):
                model = meter.attach(load(HookedTransformer.from_pretrained))
                before = weight_hash(model)
                assert before==smoke["weight_sha256"]
                graph = Graph.from_model(model)
                ds = dataset(model,frame,"train")
            loader = ds.to_dataloader(20)
            metric = partial(get_metric("logit_diff","ioi",model.tokenizer,model),mean=True,loss=True)
            original_backward = torch.Tensor.backward
            def backward(tensor, *args, **kwargs):
                meter.counts["backward_calls"] += 1
                return original_backward(tensor,*args,**kwargs)
            with meter.stage("official_eap_ig_inputs"), patch.object(torch.Tensor,"backward",backward):
                attribute(model,graph,loader,metric,"EAP-IG-inputs","patching",ig_steps=5,
                          intervention_dataloader=loader,mc_seed=0)
            assert before==weight_hash(model)
            raw = graph.scores[graph.real_edge_mask.bool()].detach().cpu()
            assert torch.isfinite(raw).all()
            raw_path = save_rank(out,"eapig_qwen_raw",raw)
            files = {p.relative_to(out).as_posix():sha(p) for p in (raw_path,frozen,frozen.with_suffix(".sha256"))}
            for key, absolute in zip(REFS,(True,False),strict=True):
                ranked = rank_order(graph,raw,absolute)
                scores = ordinal(ranked)
                check_rank(graph,scores,ranked)
                real = graph.real_edge_mask.bool()
                for n in range(1, len(raw), 8321):
                    graph.scores[real] = raw
                    graph.apply_topn(n,absolute,level="edge",prune=True)
                    original = graph.in_graph.clone()
                    graph.scores[real] = scores
                    graph.apply_topn(n,False,level="edge",prune=True)
                    assert torch.equal(original,graph.in_graph)
                path = save_rank(out,key,scores)
                files[path.relative_to(out).as_posix()] = sha(path)
            freeze_json(done,dict(files=files,float32_weight_sha256=before,counts=meter.counts,stages=meter.rows))
        finally:
            close_meter(meter)


def training_identity(out, p, arm, seed):
    return dict(protocol_sha256=sha(out/TRAIN),implementation_commit=p["implementation_commit"],arm=arm,seed=seed,
                stream=p["artifacts"][f"stream_{seed}.csv"], weight=p["weight_sha256"],source_status="")


def train(out, arm, seed, pilot=False):
    p=protocol(out)
    if arm not in ARMS or seed not in SEEDS or (pilot and (arm,seed)!=("m1q",42)):
        raise ValueError("Unregistered training trajectory")
    selection = checked_json(out/"selected_reference.json")
    assert selection["protocol_sha256"]==sha(out/TRAIN)
    if not pilot:
        require_pilot(out)
    train_trajectory(out,out,p,arm,seed,training_identity(out,p,arm,seed))


def train_trajectory(source,out,p,arm,seed,ident):
    """Share the exact Gate 6C streams and objective with the independent-edge control."""
    if arm not in (*ARMS,"flat") or seed not in SEEDS:
        raise ValueError("Unknown arm or seed")
    key=f"{arm}_s{seed}"
    folder=out/"training"/key
    folder.mkdir(parents=True,exist_ok=True)
    if verified(folder,ident):
        check_files(read(folder/"rankings.json"),out)
        return
    frame=pd.read_csv(source/"discovery.csv",keep_default_na=False)
    plan=pd.read_csv(source/f"stream_{seed}.csv",float_precision="round_trip")
    def callback(original, loss, env, ds, meter, options, before):
        model,graph=meter.model,env["graph"]
        assert before==p["weight_sha256"] and torch.cuda.get_device_name()==p["hardware"]
        edges=p["configuration"]["edges"]
        assert len(graph.edges)==edges
        ids=groups(graph)
        assert sha256(ids.astype("<i8").tobytes()).hexdigest()==p["configuration"]["group_ids_sha256"]
        ad=Hierarchy(kind="bypass") if arm=="flat" else Hierarchy(ids,device="cuda",gamma=0)
        if arm in ("m1q","flat"):
            with np.load(source/"targets.npz",allow_pickle=False) as targets:
                full=torch.as_tensor(targets["full"],device="cuda").detach()
            original_loss=loss
            loss=with_logits(original_loss,model,env,lambda logits,labels,row:
                             ((logits.gather(1,labels).diff().neg().squeeze()-full[row])/p["D_Q"]).square())
        with meter.stage("train"):
            learn(original,edges,loss,ad,plan,target=5000,folder=folder/"checkpoints",identity=ident,meter=meter,**options)
        ranked_files={}
        for step in (1000,5000):
            cp=folder/"checkpoints"/f"step_{step:06d}.pt"
            state=checked_checkpoint(cp,ident)
            if arm=="flat":
                assert state["scores"].shape==(edges,) and torch.isfinite(state["scores"]).all()
                assert torch.equal(state["scores"],state["effective_scores"])
            log=np.asarray(state["train_log"])
            np.testing.assert_array_equal(log[:,1],plan.k.iloc[:step])
            assert np.isfinite(log).all()
            ranked=rank_order(graph,state["effective_scores"])
            scores=ordinal(ranked)
            check_rank(graph,scores,ranked)
            path=save_rank(out,key if step==5000 else key+"_1000",scores)
            for file in (path,cp):
                ranked_files[file.relative_to(out).as_posix()] = sha(file)
        write_json(folder/"rankings.json",ranked_files)
        return ranked_files
    with attempt(out,"train_"+key) as work:
        _, receipt=official_training(work,seed,frame,callback)
        write_json(folder/"accounting.json",receipt)
        marker(folder,ident,[folder/"accounting.json",folder/"rankings.json"])


def require_pilot(out):
    pilot=checked_json(out/"pilot.json")
    assert pilot["passed"] and pilot["protocol_sha256"]==sha(out/TRAIN)
    return pilot


def ranking_sha(out,p,key):
    name=f"rankings/{key}.pt"
    if key in REFS:
        expected=p["artifacts"][name]
    elif key in MEMBERS:
        expected=checked_json(out/"ensembles.json")["rankings"][key]
    else:
        arm, seed=key.split("_s")
        folder=out/"training"/key
        assert verified(folder,training_identity(out,p,arm,int(seed)))
        expected=read(folder/"rankings.json")[name]
    assert sha(out/name)==expected
    return expected


def ensembles(out):
    from eap.graph import Graph
    p=protocol(out)
    require_pilot(out)
    cfg=p["configuration"]
    graph=Graph.from_model(dict(n_layers=cfg["layers"],n_heads=cfg["heads"],d_model=cfg["hidden"],parallel_attn_mlp=False))
    record=dict(protocol_sha256=sha(out/TRAIN),rankings={},orders={},members={})
    for key,members in MEMBERS.items():
        record["members"][key]={member:ranking_sha(out,p,member) for member in members}
        member_orders=[rank_order(graph,torch.load(out/"rankings"/f"{member}.pt",weights_only=True)) for member in members]
        ordered=mean_order(member_orders)
        scores=ordinal(ordered)
        check_rank(graph,scores,ordered)
        record["rankings"][key]=sha(save_rank(out,key,scores))
        path=out/"rankings"/f"{key}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path,allow_pickle=False),ordered)
        else:
            np.save(path,ordered,allow_pickle=False)
        record["orders"][key]=sha(path)
    path=out/"ensembles.json"
    if path.exists():
        assert checked_json(path)==record
    else:
        freeze_json(path,record)


def freeze_confirmation(out):
    p=protocol(out)
    require_pilot(out)
    selection=checked_json(out/"selected_reference.json")
    built=checked_json(out/"ensembles.json")
    assert built["protocol_sha256"]==sha(out/TRAIN)
    for key, members in MEMBERS.items():
        assert built["members"][key]=={member:ranking_sha(out,p,member) for member in members}
        assert built["orders"][key]==sha(out/"rankings"/f"{key}.npy")
    record=dict(training_sha256=sha(out/TRAIN), implementation_commit=p["implementation_commit"],
                reference=selection["key"], selection_sha256=sha(out/"selected_reference.json"),
                ensembles_sha256=sha(out/"ensembles.json"), cohort_sha256=p["artifacts"]["confirmation.csv"],
                rankings={key:ranking_sha(out,p,key) for key in JOBS}, jobs=JOBS, grid=p["grid"], caps=p["caps"],
                primary=p["primary"], bootstrap_seed=p["bootstrap_seed"], bootstrap_draws=p["bootstrap_draws"],
                cmd_margin=p["cmd_margin"], classifications=["Invalid","Transferred two-goal success",
                    "CMD non-inferior only","Compact gain only","Neither"])
    path=out/CONFIRM
    if path.exists():
        assert checked_json(path)==record
    else:
        assert not (out/"evaluations/confirmation").exists()
        freeze_json(path,record)


def eval_identity(out,p,role,key):
    allowed=REFS+("m1q_s42",) if role=="development" else JOBS
    assert key in allowed
    ranking=ranking_sha(out,p,key)
    if role=="confirmation":
        c=checked_json(out/CONFIRM)
        assert c["training_sha256"]==sha(out/TRAIN) and c["rankings"][key]==ranking
        assert c["cohort_sha256"]==sha(out/"confirmation.csv")
        assert c["implementation_commit"]==p["implementation_commit"]
        assert c["selection_sha256"]==sha(out/"selected_reference.json")
        assert c["ensembles_sha256"]==sha(out/"ensembles.json")
    return dict(training_sha256=sha(out/TRAIN),confirmation_sha256=sha(out/CONFIRM) if role=="confirmation" else None,
                cohort_sha256=p["artifacts"][role+".csv"],ranking_sha256=ranking,key=key,role=role,
                implementation_commit=p["implementation_commit"],source_status="")


def evaluate(out,role,key):
    p=protocol(out)
    ident=eval_identity(out,p,role,key)
    return evaluate_ranking(out,out,p,role,key,ident)


def evaluate_ranking(source,out,p,role,key,ident):
    configure_runtime()
    from transformer_lens import HookedTransformer
    from eap.graph import Graph
    folder=out/"evaluations"/role/key
    if verified(folder,ident):
        return read(folder/"metrics.json")
    frame=pd.read_csv(source/(role+".csv"),keep_default_na=False)
    folder.mkdir(parents=True,exist_ok=True)
    with attempt(out,f"eval_{role}_{key}") as work:
        meter=LiveAccounting(work)
        started=time.perf_counter()
        try:
            with meter.stage("model_loading"):
                model=meter.attach(load(HookedTransformer.from_pretrained))
                before=weight_hash(model)
                assert before==p["weight_sha256"] and torch.cuda.get_device_name()==p["hardware"]
                ds=dataset(model,frame,"validation")
                graph=Graph.from_model(model)
                assert len(graph.edges)==p["configuration"]["edges"]
                context=dict(protocol=ident["training_sha256"],col=ident["cohort_sha256"],model=model_identity(model),
                             positions=position_identity(model,ds,20))
            with meter.stage("references"),torch.no_grad():
                cache=out/"cache"/role
                ref=clean_reference(model,ds,frame,ArrayCache(cache/"clean",context),batch=20,validate=False)
                engine=Engine(model,graph,ds,frame,ref,ArrayCache(cache/"circuits",context),20)
                graph.apply_topn(0,False,prune=True)
                empty=engine.current()
                refs=dict(baseline=torch.from_numpy(ref["margin"]).mean().item(),
                          corrupted=torch.from_numpy(empty["margin"]).mean().item())
                assert abs(refs["baseline"]-refs["corrupted"])>1e-8
            scores=torch.load(out/"rankings"/f"{key}.pt",weights_only=True)
            summary,vectors=run_ranking(engine,refs,empty,scores,meter,p["caps"])
            assert before==weight_hash(model)
            assert meter.counts["optimizer_updates"]==meter.counts["backward_calls"]==0
            summary.update(identity=ident,weight_sha256=before,counts=meter.counts,stages=meter.rows,
                           seconds=time.perf_counter()-started)
            write_json(folder/"metrics.json",summary)
            np.savez_compressed(folder/"vectors.npz",**vectors)
        finally:
            close_meter(meter)
        marker(folder,ident,[folder/"metrics.json",folder/"vectors.npz"])
    return summary
