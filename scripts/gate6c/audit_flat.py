"""Verify completed flat controls against Gate 6C and plot individual pairs."""
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.mattr_data_scaling.training import checked_checkpoint
from src.mattr_transfer import flat_control as fc


def audit():
    fc.configure()
    fc.preflight()
    out = fc.OUT
    c = fc.checked_json(fc.BASE / fc.CONFIRM)
    p = fc.protocol(fc.BASE, live=False)
    for seed in fc.SEEDS:
        folder = out / "training" / f"flat_s{seed}"
        assert fc.verified(folder, fc.identity(seed))
        fc.check_files(fc.read(folder / "rankings.json"), out)
        plan = pd.read_csv(fc.BASE / f"stream_{seed}.csv", float_precision="round_trip")
        for step in (1000, 5000):
            cp = checked_checkpoint(folder / "checkpoints" / f"step_{step:06d}.pt", fc.identity(seed))
            assert cp["completed"] == step
            prefix = plan.iloc[:step].to_csv(index=False, float_format="%.17g").encode()
            assert cp["stream_prefix_hash"] == sha256(prefix).hexdigest()
            assert cp["scores"].shape == (179749,) and torch.isfinite(cp["scores"]).all()
            assert torch.equal(cp["scores"], cp["effective_scores"])
            np.testing.assert_array_equal(np.asarray(cp["train_log"])[:, 1], plan.k.iloc[:step])
    w = fc.bootstrap(c)
    contrasts, rows, curves, anchors = [], [], [], ()
    for arm in ("m1q", "flat"):
        for suffix in fc.SUFFIXES:
            key = arm + "_" + suffix
            if arm == "m1q":
                folder = fc.old_eval(key, p, c)
            else:
                folder = out / "evaluations/confirmation" / key
                assert fc.verified(folder, fc.eval_id(key, c))
            vals, anchors, edges, rec = fc.replay(folder, c["primary"], w, anchors)
            assert rec["weight_sha256"] == p["weight_sha256"]
            rows.append(dict(key=key, actual_edges=edges, **{k:v[0] for k,v in vals.items()}))
            curves.extend(dict(key=key, **r) for r in rec["points"])
            contrasts.extend((arm, suffix, k, v) for k, v in vals.items())
    for name, data in [("metrics", rows), ("paired", fc.compare(contrasts)), ("curves", curves)]:
        pd.testing.assert_frame_equal(pd.DataFrame(data), pd.read_csv(out / f"{name}.csv"),
                                      check_dtype=False, atol=1e-10, rtol=1e-10)
    print("Verified all checkpoints at 1k and 5k, streams, 12 evaluations, curves and paired intervals.")


def plot():
    m = pd.read_csv(fc.OUT / "metrics.csv").set_index("key")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, col, title, factor in zip(axes, ["cmd","accuracy","kl"],
            ["Full-grid CMD ↓","IOI accuracy (%) ↑","Full-vocabulary KL ↓"], [1,100,1]):
        for i, seed in enumerate(fc.SEEDS):
            a, b = m.loc[f"flat_s{seed}",col]*factor, m.loc[f"m1q_s{seed}",col]*factor
            ax.plot([a,b], [i,i], lw=2, color="#9caaba", zorder=1)
            ax.scatter(a,i,marker="s",s=46,color="#cc5a16",label="Ordinary" if not i else None)
            ax.scatter(b,i,s=55,color="#03658c",label="Hierarchical" if not i else None)
        ax.set_yticks(range(5), [f"Seed {s}" for s in fc.SEEDS])
        ax.set_ylim(4.6,-.6)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="x", color="#e4e8ec")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.margins(x=.1)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0,-.12), frameon=False, ncol=2)
    fig.savefig(fc.OUT / "seed_pairs.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    audit()
    plot()
