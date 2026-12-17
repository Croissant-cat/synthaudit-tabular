"""External baseline: CTGAN trained on the minority class only.

For the leakage audit the generator's label access is controlled by the subset
of real minority rows it is trained on: full (all positives) or the same 10%
subset the downstream classifier may use.  CTGAN is fit on the minority rows
only, so every sample is a minority sample by construction.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctgan import CTGAN  # noqa: E402
from src.data import DATASET_SPECS, Encoding, Split, prepare_dataset  # noqa: E402
from src.evaluate import needed_synthetic_count  # noqa: E402
from src.utils import RUN_DIR, get_logger, save_json  # noqa: E402

log = get_logger()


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adult", choices=["adult", "bank"])
    ap.add_argument("--ratio", type=float, default=0.05)
    ap.add_argument("--budgets", nargs="+", type=float, default=[1.0, 0.10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=200)
    args = ap.parse_args()
    spec = DATASET_SPECS[args.dataset]
    target = spec["target"]
    features = spec["num_cols"] + spec["cat_cols"]
    base_tag = f"{args.dataset}_r{int(round(args.ratio * 100)):02d}"
    device = torch.cuda.is_available()

    for budget in args.budgets:
        tag = base_tag if budget >= 1.0 else f"{base_tag}_b{int(round(budget * 100)):02d}"
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            data = prepare_dataset(args.dataset, args.ratio, seed=0)
            if budget < 1.0:
                data = reduce_labels(data, budget, seed)
            pos_df = data.train.df[data.train.df[target] == 1][features].reset_index(drop=True)
            model = CTGAN(epochs=args.epochs, batch_size=args.batch_size, verbose=False,
                          enable_gpu=device)
            t0 = time.time()
            model.fit(pos_df, discrete_columns=spec["cat_cols"])
            fit_sec = time.time() - t0
            n_syn = needed_synthetic_count(data)
            syn = model.sample(n_syn)
            syn[target] = 1
            enc = data.preprocessor.transform(syn)
            rd = RUN_DIR / tag / f"ctgan_s{seed}"
            rd.mkdir(parents=True, exist_ok=True)
            np.savez(rd / "samples_all.npz", num=enc.num, cat=enc.cat, y=enc.y)
            np.savez(rd / "samples_pool.npz", num=enc.num, cat=enc.cat, y=enc.y)
            syn.to_csv(rd / "samples_all.csv", index=False)
            syn.to_csv(rd / "samples_pool.csv", index=False)
            save_json({"model": "ctgan", "seed": seed, "budget": budget, "n_train": len(pos_df),
                       "n_syn": n_syn, "epochs": args.epochs, "fit_sec": fit_sec,
                       "device": "cuda" if device else "cpu"}, rd / "train_log.json")
            log.info("[%s] ctgan s%d n_train=%d n_syn=%d fit=%.1fs", tag, seed, len(pos_df), n_syn, fit_sec)


if __name__ == "__main__":
    main()
