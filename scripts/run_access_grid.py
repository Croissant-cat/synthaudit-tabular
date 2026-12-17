"""2-D label-access grid: generator label budget g x downstream label budget d.

Generator bundles already exist for g in {10, 25, 50, 100}%.  We cross them with
downstream budgets d in {10, 25, 50, 100}% and evaluate the same augmentation
protocol.  The diagonal g == d is the leakage-controlled setting; cells with
g > d are the naive label-budget setting (generator saw withheld labels).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Encoding, Split, prepare_dataset  # noqa: E402
from src.evaluate import fit_evaluate, load_bundle, make_synthetic  # noqa: E402
from src.utils import FIG_DIR, RUN_DIR, TABLE_DIR, get_logger  # noqa: E402

log = get_logger()
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})
BUDGETS = [0.10, 0.25, 0.50, 1.00]
MODELS = ["ddpm", "vae", "gan"]


def reduce_labels(data, budget: float, seed: int):
    pos = np.flatnonzero(data.train.enc.y == 1)
    perm = np.random.default_rng(seed).permutation(pos)[: max(int(round(budget * len(pos))), 20)]
    keep = np.concatenate([np.flatnonzero(data.train.enc.y == 0), perm])
    keep.sort()
    enc = Encoding(num=data.train.enc.num[keep], cat=data.train.enc.cat[keep], y=data.train.enc.y[keep])
    df = data.train.df.iloc[keep].reset_index(drop=True)
    data.train = Split(name="train", df=df, enc=enc,
                       meta={"n": len(df), "n_pos": int(enc.y.sum()), "prevalence": float(enc.y.mean())})
    return data


def main():
    rows = []
    base_cache = {}
    data_cache = {}
    for d in BUDGETS:
        for seed in range(5):
            data = prepare_dataset("adult", 0.05, seed=0)
            if d < 1.0:
                data = reduce_labels(data, d, seed)
            data_cache[(d, seed)] = data
            empty = Encoding(num=np.zeros((0, data.preprocessor.n_num), dtype=np.float32),
                             cat=np.zeros((0, data.preprocessor.n_cat), dtype=np.float32),
                             y=np.zeros(0, dtype=np.int64))
            base_cache[(d, seed)] = fit_evaluate(data, empty, "hgb", seed)["auc"]
        log.info("baselines done for d=%.2f", d)

    for model in MODELS:
        for g in BUDGETS:
            tag = "adult_r05" if g >= 1.0 else f"adult_r05_b{int(round(g * 100)):02d}"
            for seed in range(5):
                bundle = load_bundle(RUN_DIR / tag / f"{model}_s{seed}", model, seed)
                for d in BUDGETS:
                    data = data_cache[(d, seed)]
                    synth = make_synthetic(f"{model}_all", data, bundle, seed)
                    m = fit_evaluate(data, synth, "hgb", seed)
                    base = base_cache[(d, seed)]
                    rows.append({"model": model, "g": g, "d": d, "seed": seed,
                                 "auc": m["auc"], "base_auc": base, "delta": m["auc"] - base})
            log.info("done %s g=%.2f", model, g)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_access_grid.csv", index=False)
    agg = out.groupby(["model", "g", "d"]).delta.mean().reset_index()
    agg.to_csv(TABLE_DIR / "table_access_grid_agg.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, model in zip(axes, MODELS):
        sub = agg[agg.model == model]
        mat = sub.pivot(index="g", columns="d", values="delta").loc[BUDGETS, BUDGETS]
        im = ax.imshow(mat.to_numpy(), cmap="RdBu_r", vmin=-0.04, vmax=0.04)
        ax.set_xticks(range(len(BUDGETS)), [f"{int(b*100)}%" for b in BUDGETS])
        ax.set_yticks(range(len(BUDGETS)), [f"{int(b*100)}%" for b in BUDGETS])
        ax.set_xlabel("downstream labels d")
        ax.set_ylabel("generator labels g")
        ax.set_title(model.upper())
        for i in range(len(BUDGETS)):
            for j in range(len(BUDGETS)):
                ax.text(j, i, f"{mat.iloc[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(mat.iloc[i, j]) > 0.025 else "black")
        ax.plot([0, 3], [0, 3], color="k", lw=1.0, ls="--")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Δ ROC-AUC vs. no augmentation")
    fig.suptitle("Label-access surface: diagonal g=d is leakage-controlled", y=1.02)
    fig.savefig(FIG_DIR / "fig26_access_grid.png", bbox_inches="tight")
    plt.close(fig)
    print(agg.pivot_table(index=["model", "g"], columns="d", values="delta").round(4).to_string())


if __name__ == "__main__":
    main()
