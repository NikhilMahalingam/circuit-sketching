"""Float32 Qwen adapter around pinned MIB graph and the original MAttr edge closure."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import inspect
import random
import sys

import numpy as np
import pandas as pd
import torch

from src.mattr_data_scaling.core import configure_runtime, close_meter
from src.mattr_data_scaling.training import learn
from src.mattr_faithful.training import with_logits, Finished
from src.mattr_hierarchy.adapter import Hierarchy
from src.mattr_hierarchy.runner import weight_hash
from src.mattr_optimization.common import MIB, UPSTREAM, write_json
from src.mattr_optimization.gate0 import check_patching
from src.mattr_optimization.gate1 import LiveAccounting
from .audit import MODEL, REVISION, DATA


def load(loader):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = loader(MODEL, revision=REVISION, tokenizer=tokenizer, dtype=torch.float32,
                   device="cuda", attn_implementation="eager").eval().requires_grad_(False)
    model.cfg.use_split_qkv_input = model.cfg.use_attn_result = model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    assert model.cfg.dtype == torch.float32
    return model


def stream(edges, seed, size=10000, steps=5000):
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    return pd.DataFrame({"step": range(1,steps+1), "row": [rng.randrange(size) for _ in range(steps)],
                         "k": [1 + (edges-1)*torch.rand(1, generator=gen).item() for _ in range(steps)]})


def groups(graph):
    shape = graph.real_edge_mask.shape
    receivers = {}
    for edge in graph.edges.values():
        coordinate = tuple(i % n for i,n in zip(edge.matrix_index, shape, strict=True))
        receivers[coordinate] = (edge.child.name, edge.qkv or "")
    keys = sorted(receivers.values())
    ids = {name:i for i,name in enumerate(sorted(set(keys)))}
    return np.array([ids[receivers[tuple(pair)]] for pair in graph.real_edge_mask.nonzero().tolist()])


def references(model, ds, graph, batch=20):
    from eap.evaluate import evaluate_baseline, evaluate_graph
    from MIB_circuit_track.metrics import get_metric
    metric = partial(get_metric("logit_diff","ioi",model.tokenizer,model), mean=False, loss=False)
    loader = ds.to_dataloader(batch)
    graph.apply_topn(0, absolute=False, prune=True)
    with torch.no_grad():
        full = evaluate_baseline(model, loader, metric, quiet=True)
        empty = evaluate_graph(model, graph, loader, metric, quiet=True, intervention="patching")
    d = full.mean().item()-empty.mean().item()
    assert np.isfinite(d) and abs(d) > 1e-8
    return full,empty,d


def official_training(work, seed, frame, callback, steps=5000):
    configure_runtime()
    import matryoshka_attribution as package
    from transformer_lens import HookedTransformer
    from MIB_circuit_track.dataset import HFEAPDataset

    meter = LiveAccounting(work)
    original_model = HookedTransformer.from_pretrained
    original_data = HFEAPDataset.__init__
    original_learn = package.learn_scores
    original_backward = torch.Tensor.backward
    state = SimpleNamespace()

    def factory(*args, **kwargs):
        with meter.stage("model_loading"):
            model = meter.attach(load(original_model))
            state.before = weight_hash(model)
        return model

    def data_init(ds, *args, **kwargs):
        assert kwargs["split"] == "train"
        original_data(ds,*args,**kwargs)
        ds.dataset = ds.dataset.select(frame.official_filtered_index.astype(int).tolist())
        for i, row in enumerate(frame.itertuples()):
            assert ds[i] == (row.clean_prompt,row.corrupted_prompt,[row.correct_token,row.incorrect_token])
        state.ds = ds

    def backwards(tensor, *args, **kwargs):
        meter.counts["backward_calls"] += 1
        return original_backward(tensor,*args,**kwargs)

    def intercept(total, loss, **kwargs):
        env = inspect.getclosurevars(loss).nonlocals
        assert not env["corrupt_topk"] and total == len(env["graph"].edges)
        for key in ("steps","on_step","log_every"):
            kwargs.pop(key)
        state.result = callback(original_learn, loss, env, state.ds, meter, kwargs, state.before)
        raise Finished

    argv = ["edge","--mib-path",str(MIB),"--model","qwen2.5","--task","ioi","--steps",str(steps),
            "--k-schedule","uniform","--masking","topk","--mode","iso","--lr",".05","--T",".5",
            "--n_iters","30","--optimizer","adam","--seed",str(seed),"--cf-cache-gb","4",
            "--batch-size","20","--no-wandb","--output",str(work/"unused")]
    spec = importlib.util.spec_from_file_location("gate6c_official_edge",UPSTREAM/"scripts/mib/eval_mib_edge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        with patch.object(HookedTransformer,"from_pretrained",factory), patch.object(HFEAPDataset,"__init__",data_init), \
             patch.object(package,"learn_scores",intercept), patch.object(torch.Tensor,"backward",backwards), patch.object(sys,"argv",argv):
            try:
                module.main()
            except Finished:
                pass
        assert state.before == weight_hash(meter.model)
        assert all(not p.requires_grad and p.grad is None for p in meter.model.parameters())
        return state.result, dict(weight_sha256=state.before, counts=meter.counts.copy(), stages=meter.rows)
    finally:
        close_meter(meter)


def smoke(out):
    from transformers import AutoTokenizer
    from MIB_circuit_track.dataset import HFEAPDataset
    from src.mattr_data_scaling.design import official_rows
    from src.mattr_fidelity_splice.core import attempt
    from eap.evaluate import evaluate_graph
    from MIB_circuit_track.metrics import get_metric

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    ds = HFEAPDataset(DATA,tok,split="train",task="ioi",model_name="qwen2.5",num_examples=50)
    frame = official_rows(ds)

    def checks(original, loss, env, ds, meter, options, weight):
        graph = env["graph"]
        model = meter.model
        count = len(graph.edges)
        with meter.stage("hard_mask_checks"):
            check_patching(loss,SimpleNamespace(datasets={"train":ds}),model,meter.out)
        with meter.stage("discovery_reference_smoke"):
            full, empty, d = references(model,ds,graph)
            for i in (0, 1, 2):
                with torch.no_grad(), patch.object(random,"randint",return_value=i):
                    measured = -loss(torch.ones(count,device="cuda")).item()
                    np.testing.assert_allclose(measured,full[i].item(),rtol=1e-5,atol=5e-5)
                    assert ((measured - full[i].item())/d)**2 < 1e-8
                    measured = -loss(torch.zeros(count,device="cuda")).item()
                    np.testing.assert_allclose(measured,empty[i].item(),rtol=1e-5,atol=5e-5)
        ad = Hierarchy(groups(graph),device="cuda",gamma=0)
        target = full.detach().cuda()
        apply = with_logits(loss,model,env,lambda logits, labels, row:
                            ((logits.gather(1,labels).diff().neg().squeeze()-target[row])/d).square())
        plan = stream(count,42,len(ds),30)
        with meter.stage("score_only_smoke"):
            result = learn(original,count,apply,ad,plan,target=30,folder=meter.out/"checkpoint",
                           identity="discovery_smoke",meter=meter,**options)
        assert np.isfinite(meter.grad_norms).all() and max(meter.grad_norms) > 0
        assert result["effective_scores"].abs().sum() > 0
        with meter.stage("pruned_evaluation_smoke"), torch.no_grad():
            graph.scores[graph.real_edge_mask.bool()] = result["effective_scores"]
            graph.apply_topn(int(.01*count),absolute=False,level="edge",prune=True)
            metric=partial(get_metric("logit_diff","ioi",model.tokenizer,model),mean=False,loss=False)
            values=evaluate_graph(model,graph,ds.to_dataloader(20),metric,quiet=True,intervention="patching")
            assert len(values)==50 and torch.isfinite(values).all()
        return dict(smoke_denominator=d, edge_count=count, peak_gradient=max(meter.grad_norms), rows=50)

    with attempt(out,"qwen_gpu_smoke") as work:
        result, audit = official_training(work,42,frame,checks,steps=30)
        result.update(audit, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                      cuda=torch.version.cuda, smoke_prompt_hashes=frame[["clean_sha256","corrupted_sha256"]].to_dict("records"))
        write_json(out/"smoke.json",result)
        print(result["gpu"], result["counts"])
