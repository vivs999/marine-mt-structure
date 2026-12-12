"""Repeated group cross-validation, stratified for habitat. No single hold-out.

The published design uses GroupShuffleSplit to make one hold-out split. That
split keeps each species in one group, but it does not stratify by habitat. As a
result, the class balance of the test set is random. The polar class gets from
3 to 14 test records, and this number changes with the seed.

This script predicts every record. For habitat, each repeat uses
StratifiedGroupKFold. It keeps each species in one fold, and it balances the
habitat classes in each fold. For SST, which is continuous, each repeat uses a
shuffled GroupKFold. It keeps each species in one fold. In each repeat, a model
that did not see the species of a record predicts that record one time. The
script calculates the scores for each repeat, and then gives a summary of the
repeats.

The script does not train the folds in parallel processes. Each model uses all
of the cores through `n_jobs=-1`. At 307 records, one Random Forest model does
not become much faster with more cores, so parallel processes can look better.
A measurement showed that they are slower. On an M3, 8 models on the ESM-2
matrix train in 3.9 s, one after the other, with `n_jobs=-1`. With `n_jobs=1`,
the same 8 models train in 3.9 s across 8 threads and in 6.7 s across 8
processes. It takes more time to send a 307 by 2560 matrix to each process
than to train the models. Threads do not help, because `n_jobs=-1` already uses
all of the cores. The fastest option is to train the models one after the other with
`n_jobs=-1`.

The script has no GPU path. scikit-learn tree ensembles run on the CPU on all
platforms. The GPU versions of these models need CUDA. In this project, only
the ESM-2 embeddings use a GPU. `src/generate_esm2_embeddings.py` selects CUDA
or Metal if one of them is available.

Usage, from the repository root:
    python3 src/robust_eval.py [feature_set]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support, r2_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

from src.train_multitarget import get_feature_matrix, load_data  # noqa: E402

N_REPEATS = 10
N_SPLITS = 5


def clf() -> Pipeline:
    """Make the classifier with the same configuration as src/train_multitarget.py."""
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1)),
    ])


def reg() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("reg", RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1)),
    ])


def _oof(make, X, y, splits, dtype):
    """Return the out-of-fold predictions, with one array for each repeat.

    The models train one after the other. Each model uses all of the cores
    through `n_jobs=-1`. A measurement showed that this is the fastest method.
    Refer to the module docstring.
    """
    out = []
    for _, folds in splits:
        oof = np.empty(len(y), dtype=dtype)
        for tr, te in folds:
            oof[te] = make().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        out.append(oof)
    return out


def summarise(name: str, vals: list[float]) -> None:
    a = np.array(vals)
    lo, hi = np.percentile(a, [2.5, 97.5])
    print(f"  {name:24s} mean={a.mean():.3f}  SD={a.std():.3f}  "
          f"95% range [{lo:.3f}, {hi:.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("features", nargs="?", default="metalbound+esm2")
    args = ap.parse_args()

    df = load_data()
    X = get_feature_matrix(df, feature_mode=args.features)
    groups = LabelEncoder().fit_transform(df["organism"].values)
    print(f"cohort {len(df)} records, {len(set(groups))} species, "
          f"features={args.features} {X.shape}\n")

    y = df["habitat_type"].values
    # A model cannot learn or predict the single hydrothermal_vent record.
    # With this record, the 4-class macro F1 decreases by about 0.21, and this
    # decrease is an artifact. The script excludes the record and reports this.
    keep = pd.notna(y) & (y != "hydrothermal_vent")
    Xc = X[keep].reset_index(drop=True)
    yc, gc = y[keep], groups[keep]

    csplits = [
        (rep, list(StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=rep).split(Xc, yc, groups=gc)))
        for rep in range(N_REPEATS)
    ]
    acc, f1s, oofs = [], [], []
    for oof in _oof(clf, Xc, yc, csplits, object):
        acc.append(accuracy_score(yc, oof))
        f1s.append(f1_score(yc, oof, average="macro"))
        oofs.append(oof)
    # The per-class scores use the out-of-fold predictions of all repeats together.
    classes = sorted(set(yc))
    prec, rec, f1c, _ = precision_recall_fscore_support(
        np.tile(yc, N_REPEATS), np.concatenate(oofs), labels=classes)
    per_class = {
        c: {"precision": float(p), "recall": float(r), "f1": float(f),
            "n": int((yc == c).sum())}
        for c, p, r, f in zip(classes, prec, rec, f1c)
    }

    ys = pd.to_numeric(df["sst_mean_c"], errors="coerce").values
    ok = pd.notna(ys)
    Xs = X[ok].reset_index(drop=True)
    ys_, gs = ys[ok], groups[ok]
    rsplits = []
    for rep in range(N_REPEATS):
        order = np.random.RandomState(rep).permutation(len(ys_))
        folds = [(order[tr], order[te]) for tr, te in
                 GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep).split(
                     Xs.iloc[order], ys_[order], groups=gs[order])]
        rsplits.append((rep, folds))
    r_vals, r2_vals = [], []
    for oof in _oof(reg, Xs, ys_, rsplits, float):
        r_vals.append(np.corrcoef(ys_, oof)[0, 1])
        r2_vals.append(r2_score(ys_, oof))

    print(f"Repeated stratified group CV, {N_REPEATS} repeats x {N_SPLITS} folds")
    print(f"Every one of {keep.sum()} records predicted by a model blind to its species.")
    print("Habitat is scored over the 3 real classes. The 1-record "
          "hydrothermal_vent class is excluded.\n")
    summarise("habitat accuracy", acc)
    summarise("habitat macro F1", f1s)
    for c, s in per_class.items():
        print(f"  {c:24s} precision={s['precision']:.3f}  recall={s['recall']:.3f}  "
              f"F1={s['f1']:.3f}  n={s['n']}")
    print()
    summarise("SST Pearson r", r_vals)
    summarise("SST R2", r2_vals)

    out = Path("results/robust_eval")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{args.features.replace('+', '_')}.json"
    with open(dest, "w") as fh:
        json.dump({
            "feature_set": args.features,
            "n_records": int(keep.sum()),
            "n_species": int(len(set(gc))),
            "n_repeats": N_REPEATS,
            "n_splits": N_SPLITS,
            "habitat_accuracy_mean": float(np.mean(acc)),
            "habitat_accuracy_sd": float(np.std(acc)),
            "habitat_f1_macro_mean": float(np.mean(f1s)),
            "habitat_f1_macro_sd": float(np.std(f1s)),
            "habitat_per_class": per_class,
            "sst_pearson_mean": float(np.mean(r_vals)),
            "sst_pearson_sd": float(np.std(r_vals)),
            "sst_r2_mean": float(np.mean(r2_vals)),
            "sst_r2_sd": float(np.std(r2_vals)),
        }, fh, indent=2)
    print(f"\nsaved -> {dest}")


if __name__ == "__main__":
    main()
