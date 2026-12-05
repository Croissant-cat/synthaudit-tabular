"""Record-level leakage probe.

Membership-inference style test: are the *withheld* real minority records closer
to the synthetic samples of a generator that saw them (full-label generator) than
to those of a generator that did not (10%-label generator)?

For each seed we compare the nearest-neighbour distance of withheld records vs
held-out test records to the synthetic minority samples, and report the AUC of
using -distance as a membership score.  AUC = 0.5 means no record-level signal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import prepare_dataset  # noqa: E402
from src.evaluate import load_bundle  # noqa: E402
from src.utils import FIG_DIR, RUN_DIR, TABLE_DIR, get_logger  # noqa: E402

log = get_logger()
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
COL = {"vae": "#8172B3", "gan": "#C44E52", "ddpm": "#55A868"}


def distances(syn: np.ndarray, real: np.ndarray, k: int = 5) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k).fit(syn)
    d, _ = nn.kneighbors(real)
    return d.mean(axis=1)


def main():
    data = prepare_dataset("adult", 0.05, seed=0)
    pos = np.flatnonzero(data.train.enc.y == 1)
    test_pos = np.flatnonzero(data.test.enc.y == 1)
    rows = []
    for seed in range(5):
        perm = np.random.default_rng(seed).permutation(pos)
        budget = perm[: max(int(round(0.10 * len(perm))), 20)]
        withheld = perm[max(int(round(0.10 * len(perm))), 20):]
        real_withheld = np.hstack([data.train.enc.num[withheld], data.train.enc.cat[withheld]])
        real_test = np.hstack([data.test.enc.num[test_pos], data.test.enc.cat[test_pos]])
        for model in ["ddpm", "vae", "gan"]:
            for proto, tag in [("full", "adult_r05"), ("budget", "adult_r05_b10")]:
                rd = RUN_DIR / tag / f"{model}_s{seed}"
                if not (rd / "samples_all.npz").exists():
                    continue
                b = load_bundle(rd, model, seed)
                n = min(4400, len(b.all_enc.y))  # equalise synthetic budget
                syn = np.hstack([b.all_enc.num[:n], b.all_enc.cat[:n]])
                d_w = distances(syn, real_withheld)
                d_t = distances(syn, real_test)
                y = np.r_[np.ones(len(d_w)), np.zeros(len(d_t))]
                score = -np.r_[d_w, d_t]
                rows.append({"seed": seed, "model": model, "protocol": proto,
                             "auc": roc_auc_score(y, score),
                             "d_withheld": float(np.median(d_w)),
                             "d_test": float(np.median(d_t))})
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_leakage_probe.csv", index=False)
    agg = out.groupby(["model", "protocol"]).auc.agg(["mean", "std"]).reset_index()
    agg.to_csv(TABLE_DIR / "table_leakage_probe_agg.csv", index=False)
    print(agg.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    models = ["ddpm", "vae", "gan"]
    x = np.arange(len(models))
    for i, (proto, label, color) in enumerate([("full", "full-label generator", "#DD8452"),
                                               ("budget", "10%-label generator", "#4C72B0")]):
        sub = agg[agg.protocol == proto].set_index("model").reindex(models)
        ax.bar(x + (i - 0.5) * 0.36, sub["mean"], yerr=sub["std"], capsize=2, width=0.34,
               color=color, label=label)
    ax.axhline(0.5, color="k", ls="--", lw=0.8, label="no signal (0.5)")
    ax.set_xticks(x, [m.upper() for m in models])
    ax.set_ylim(0.4, 0.8)
    ax.set_ylabel("membership-inference AUC")
    ax.set_title("Withheld-record proximity to synthetic data")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig25_leakage_probe.png", bbox_inches="tight")
    plt.close(fig)
    log.info("saved leakage probe")


if __name__ == "__main__":
    main()
