import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.mattr_transfer import flat_control as fc
from src.mattr_data_scaling.training import learn
from src.mattr_hierarchy.adapter import Hierarchy


def test_flat_matches_official_and_resumes(tmp_path):
    fc.configure()
    from matryoshka_attribution import learn_scores
    plan = fc.stream(19, 42, size=7, steps=8)
    args = dict(device="cpu", lr=.05, T=.5, n_iters=30)
    def objective(mask, row):
        return ((mask[0] - mask[1] - (row+1)/8) / 2).square()

    class Sampler:
        index = -1

        def sample(self):
            self.index += 1
            return float(plan.k.iloc[self.index])

    sampler = Sampler()
    expected = learn_scores(19, lambda m: objective(m, plan.row.iloc[sampler.index]),
                            k_sampler=sampler, steps=8, log_every=0, **args)
    for target in (3, 8):
        state = learn(learn_scores, 19, lambda m: objective(m, random.randint(0, 6)),
                      Hierarchy(kind="bypass"), plan, target=target, folder=tmp_path,
                      identity={"arm":"flat"}, **args)
    assert torch.equal(state["scores"], state["effective_scores"])
    assert torch.equal(state["scores"], expected.scores)
    assert state["scores"].abs().sum() > 0


def test_seed_average_excludes_ensemble():
    records = [(arm, suffix, "cmd", np.full(6, i if arm=="m1q" else 1.))
               for arm in ("m1q","flat") for i,suffix in enumerate(fc.SUFFIXES)]
    rows = {row["comparison"]:row for row in fc.compare(records)}
    assert rows["seed_mean"]["difference"] == 1
    assert rows["ens5"]["difference"] == 4
    assert rows["s42"]["high95"] == -1


def test_isolation_and_freeze(tmp_path):
    assert fc.BASE != fc.OUT and fc.BASE.parent == fc.OUT.parent
    assert fc.KEYS == [f"flat_s{i}" for i in range(42,47)] + ["flat_ens5"]
    dest = tmp_path/"control.json"
    fc.freeze_or_check(dest, {"arm":"flat"})
    fc.freeze_or_check(dest, {"arm":"flat"})
    with pytest.raises(ValueError):
        fc.freeze_or_check(dest, {"arm":"m1q"})


def test_first_launch_and_restart(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    out = tmp_path / "results" / "gate6c_flat"
    monkeypatch.setattr(fc, "OUT", out)
    monkeypatch.setattr(fc, "PLAN", out / "control.json")
    monkeypatch.setattr(fc.sys, "argv", ["flat_control"])
    monkeypatch.setattr(fc, "preflight", lambda: {"arm": "flat"})
    run = Mock()
    monkeypatch.setattr(fc.subprocess, "run", run)
    for _ in range(2):
        run.reset_mock()
        fc.main()
        assert (out / "locks" / "campaign.lock").is_file()
        assert fc.checked_json(fc.PLAN) == {"arm": "flat"}
        assert run.call_count == 13
        assert run.call_args_list[0].args[0][-1] == "flat_s42"
        assert run.call_args_list[-1].args[0][-1] == "analyze"
