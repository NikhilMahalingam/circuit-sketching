"""Audit Qwen graph and official IOI eligibility without loading model weights."""

import argparse
from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from src.mattr_optimization.common import ROOT, MIB, UPSTREAM, configure, git, sha, write_json

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATA = "mib-bench/ioi"
REQUIRED = 10_000
DEFAULT = ROOT / "results/mattr_transfer/gate6c"


def inspect(out, offline):
    configure()
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from eap.graph import Graph
    from MIB_circuit_track.dataset import HFEAPDataset
    from MIB_circuit_track.utils import MODEL_NAME_TO_FULLNAME
    from src.mattr_hierarchy.adapter import Hierarchy

    assert MODEL_NAME_TO_FULLNAME["qwen2.5"] == MODEL
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=offline,
                                 allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                                                 "vocab.json", "merges.txt"])
    from pathlib import Path
    snapshot = Path(snapshot)
    assert snapshot.name == REVISION
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    graph = Graph.from_model(dict(n_layers=config.num_hidden_layers, n_heads=config.num_attention_heads,
                                  d_model=config.hidden_size, parallel_attn_mlp=False))
    count = int(graph.real_edge_mask.sum())
    shape = graph.real_edge_mask.shape
    by_coordinate = {}
    for edge in graph.edges.values():
        pair = tuple(int(i) % size for i, size in zip(edge.matrix_index, shape, strict=True))
        receiver = graph.backward_index(edge.child, edge.qkv, attn_slice=False)
        assert pair == (graph.forward_index(edge.parent, attn_slice=False), receiver % shape[1])
        assert pair not in by_coordinate
        by_coordinate[pair] = (edge.name, edge.child.name, edge.qkv or "")
    coordinates = [tuple(row) for row in graph.real_edge_mask.nonzero().tolist()]
    assert len(coordinates) == len(by_coordinate) == len(graph.edges) == count
    groups = [by_coordinate[pair][1:] for pair in coordinates]
    assert all((child.startswith("a") and port in ("q", "k", "v")) or
               (child.startswith("m") and not port) or (child == "logits" and not port)
               for child, port in groups)
    names = sorted(set(groups))
    index = {group:i for i, group in enumerate(names)}
    ids = np.array([index[group] for group in groups])
    adapter = Hierarchy(ids)
    packed = torch.randn(count + len(names), generator=torch.Generator().manual_seed(42), requires_grad=True)
    effective, centered = adapter.parts(packed)
    torch.testing.assert_close(effective, packed[:len(names)][adapter.ids] + centered)
    centered_means = np.bincount(ids, weights=centered.detach().numpy()) / np.bincount(ids)
    np.testing.assert_allclose(centered_means, 0, atol=1e-6)
    effective.square().mean().backward()
    assert torch.isfinite(packed.grad).all() and packed.grad.abs().sum() > 0
    graph.scores[graph.real_edge_mask.bool()] = torch.arange(count, dtype=torch.float32) + 1
    graph.apply_topn(count, absolute=False, level="edge", prune=True)
    assert int(graph.in_graph.sum()) == count
    graph.apply_topn(0, absolute=False, level="edge", prune=True)
    assert int(graph.in_graph.sum()) == 0

    data = {}
    for split in ("train", "validation"):
        raw = load_dataset(DATA, split=split)
        official = HFEAPDataset(DATA, tokenizer, split=split, task="ioi", model_name="qwen2.5")
        metadata = raw["metadata"]
        tokens = {name: tokenizer(" " + name, add_special_tokens=False).input_ids
                  for name in sorted({row[field] for row in metadata
                                      for field in ("indirect_object", "subject", "random_c")})}
        lengths = [tuple(len(tokens[row[field]]) for field in ("indirect_object", "subject", "random_c"))
                   for row in metadata]
        equal = [length[0] == length[1] == length[2] for length in lengths]
        assert sum(equal) == len(official)
        clean = tokenizer(list(raw["prompt"]), add_special_tokens=False, return_length=True)["length"]
        corrupt = tokenizer([row["prompt"] for row in raw["s2_io_flip_counterfactual"]],
                            add_special_tokens=False, return_length=True)["length"]
        eligible = sum(length == (1, 1, 1) and a == b and
                       tokens[row["indirect_object"]][0] != tokens[row["subject"]][0]
                       for length, a, b, row in zip(lengths, clean, corrupt, metadata, strict=True))
        data[split] = dict(raw=len(raw), official_filtered=len(official), eligible=eligible,
                           single_token_triples=lengths.count((1, 1, 1)), aligned=sum(a == b for a,b in zip(clean,corrupt)),
                           official_filtered_template_counts=dict(sorted(Counter(official.dataset["template"]).items())),
                           raw_fingerprint=raw._fingerprint, cache_sha256=sha(raw.cache_files[0]["filename"]))
    budgets = [round(count * size / 32491) for size in (60,116,180,296,640)]
    assert budgets == sorted(set(budgets))
    report = dict(model=MODEL, revision=REVISION, tokenizer_hashes={file.name:sha(file) for file in
                  sorted(snapshot.glob("tokenizer*.json"))}, architecture=config.architectures, layers=config.num_hidden_layers,
                  heads=config.num_attention_heads, kv_heads=config.num_key_value_heads, hidden=config.hidden_size,
                  commits={name:git(path,"rev-parse","HEAD").decode().strip()
                           for name,path in (("mattr",UPSTREAM),("mib",MIB),("eap",MIB/"EAP-IG"))},
                  edges=count, groups=len(names), absent_edges=graph.real_edge_mask.numel()-count,
                  edge_order_sha256=sha256("\n".join(by_coordinate[pair][0] for pair in coordinates).encode()).hexdigest(),
                  group_ids_sha256=sha256(ids.astype("<i8").tobytes()).hexdigest(),
                  dataset_revision="e5f3468f3af4c0883be35cd3bced8c711c95d286",
                  primary_cap=budgets[1], proportional_caps=budgets, data=data,
                  eligible_requirement=REQUIRED, model_forwards=0,
                  outcome="blocked_discovery_pool" if data["train"]["eligible"] < REQUIRED else "discovery_pool_eligible")
    write_json(out / "compatibility.json", report)
    print(report["outcome"], data["train"], count, budgets)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use a cached tokenizer for the pinned revision.")
    parser.add_argument("--dry-run", action="store_true", help="Print audit inputs without loading them.")
    args = parser.parse_args()
    if args.dry_run:
        print(f"{MODEL} at {REVISION}, {DATA} train and validation, output {DEFAULT}")
        return
    record = inspect(DEFAULT, args.offline)
    if record["outcome"] == "blocked_discovery_pool":
        parser.exit(2, f"Gate 6C stopped before freeze. {record['data']['train']['eligible']} eligible training rows; {REQUIRED} required.\n")


if __name__ == "__main__":
    main()
