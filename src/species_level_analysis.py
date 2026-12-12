"""Calculate the out-of-fold habitat accuracy of each species, for the phylogenetic analysis.

This script runs the habitat cross-validation of robust_eval.py again. It uses
the same cohort, the same classifier and the same splits: 10 repeats of 5-fold
StratifiedGroupKFold on the metalbound+esm2 features. In each repeat, a model
that did not see the species of a record predicts that record one time. The
accuracy of a record is the fraction of repeats with a correct prediction. The
accuracy of a species is the mean accuracy of its records.

The mean of the species accuracies, with each species weighted by its number of
records, is equal to the habitat accuracy from robust_eval.py. The two values
are equal because both are means of the same predictions.

Usage, from the repository root:
    python3 src/species_level_analysis.py

Output:
    results/species_level_analysis.csv, with the columns binomial,
    mean_accuracy and n_records.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

from src.robust_eval import N_REPEATS, N_SPLITS, _oof, clf  # noqa: E402
from src.train_multitarget import get_feature_matrix, load_data  # noqa: E402


def main() -> None:
    df = load_data()
    X = get_feature_matrix(df, feature_mode="metalbound+esm2")
    groups = LabelEncoder().fit_transform(df["organism"].values)

    y = df["habitat_type"].values
    keep = pd.notna(y) & (y != "hydrothermal_vent")
    Xc = X[keep].reset_index(drop=True)
    yc, gc = y[keep], groups[keep]
    binomials = df["organism"].str.split().str[:2].str.join(" ").values[keep]
    print(f"Records: {len(yc)}, species: {len(set(gc))}")

    csplits = [
        (rep, list(StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=rep).split(Xc, yc, groups=gc)))
        for rep in range(N_REPEATS)
    ]
    correct = np.zeros(len(yc))
    for oof in _oof(clf, Xc, yc, csplits, object):
        correct += oof == yc

    records = pd.DataFrame({"binomial": binomials, "accuracy": correct / N_REPEATS})
    species = records.groupby("binomial").agg(
        mean_accuracy=("accuracy", "mean"),
        n_records=("accuracy", "size"),
    ).reset_index()

    dest = Path("results/species_level_analysis.csv")
    species.sort_values("mean_accuracy", ascending=False).to_csv(dest, index=False)
    print(f"\nsaved -> {dest} ({len(species)} species)")
    print(f"Record-weighted accuracy: {records['accuracy'].mean():.3f}")
    print(f"Mean species accuracy:   {species['mean_accuracy'].mean():.3f}")


if __name__ == "__main__":
    main()
