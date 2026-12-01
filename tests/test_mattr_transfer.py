import numpy as np
import pytest
import torch

from src.mattr_ensemble.core import mean_order, ordinal
from src.mattr_optimization.common import configure
from src.mattr_transfer.design import JOBS, MEMBERS
from src.mattr_transfer.jobs import check_rank, rank_order, prepare_reference
from src.mattr_transfer.model import groups, stream


def test_frozen_jobs():
    assert len(set(JOBS)) == len(JOBS) == 14
    assert len(MEMBERS) == 2 and all(len(keys) == 5 for keys in MEMBERS.values())


def test_paired_stream():
    edges = 179749
    plan = stream(edges, 42)
    assert plan.iloc[:200].equals(stream(edges, 42, steps=200))
    assert plan.k.between(1, edges).all() and plan.row.between(0, 9999).all()
    assert not stream(edges, 43, steps=200).equals(plan.iloc[:200])


def test_official_graph_h2_and_mask_exports():
    configure()
    from eap.graph import Graph
    graph = Graph.from_model(dict(n_layers=24, n_heads=14, d_model=896, parallel_attn_mlp=False))
    assert len(graph.edges) == 179749
    ids = groups(graph)
    assert len(ids) == len(graph.edges) and len(np.unique(ids)) == 1033
    scores = torch.arange(len(ids), dtype=torch.float32) - 103000
    signed, absolute = rank_order(graph, scores), rank_order(graph, scores, absolute=True)
    assert signed[0] == len(ids)-1 and absolute[0] == 0
    check_rank(graph, ordinal(signed), mean_order([signed]))


def test_optional_reference_requires_explicit_approval(tmp_path):
    with pytest.raises(ValueError, match="approve-reference"):
        prepare_reference(tmp_path, False)
