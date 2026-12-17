"""Evaluate the CTGAN external baseline on the full-label setting."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Encoding, prepare_dataset  # noqa: E402
from src.evaluate import fit_evaluate, load_bundle  # noqa: E402
from src.utils import RUN_DIR, TABLE_DIR  # noqa: E402


def main():
    data = prepare_dataset("adult", 0.05, seed=0)
    rows = []
    for seed in range(5):
        b = load_bundle(RUN_DIR / "adult_r05" / f"ctgan_s{seed}", "ctgan", seed)
        m = fit_evaluate(data, b.all_enc, "hgb", seed)
        empty = Encoding(num=np.zeros((0, data.preprocessor.n_num), dtype=np.float32),
                         cat=np.zeros((0, data.preprocessor.n_cat), dtype=np.float32),
                         y=np.zeros(0, dtype=np.int64))
        base = fit_evaluate(data, empty, "hgb", seed)
        m.update({"seed": seed, "model": "ctgan", "budget": 1.0, "base_auc": base["auc"],
                  "d_auc": m["auc"] - base["auc"]})
        rows.append(m)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_ctgan_full.csv", index=False)
    print(out[["seed", "auc", "base_auc", "d_auc"]].round(4).to_string(index=False))
    print("mean delta", round(float(out.d_auc.mean()), 4))


if __name__ == "__main__":
    main()
