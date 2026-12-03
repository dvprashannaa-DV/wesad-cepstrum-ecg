"""Train and evaluate the cepstral CNN.

Expected CSVs: one row per 3-minute ECG window (126,000 samples at 700 Hz),
last column = integer class label (0 transient, 1 baseline, 2 stress,
3 amusement, 4 meditation).

Example:
    python src/train.py --train data/train.csv --test data/test.csv --features cms --seed 0
"""
import argparse, json, os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from features import welch_cepstrum, mean_subtract_per_window
from model import build_model
from evaluate import evaluate


def load(path):
    df = pd.read_csv(path)
    return df.iloc[:, :-1].values, df.iloc[:, -1].values.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--features", choices=["cepstrum", "cms"], default="cms")
    ap.add_argument("--fs", type=float, default=700)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/metrics.json")
    a = ap.parse_args()

    tf.keras.utils.set_random_seed(a.seed)

    Xtr, ytr = load(a.train)
    Xte, yte = load(a.test)
    Ctr, Cte = welch_cepstrum(Xtr, fs=a.fs), welch_cepstrum(Xte, fs=a.fs)
    if a.features == "cms":
        Ctr, Cte = mean_subtract_per_window(Ctr), mean_subtract_per_window(Cte)

    sc = StandardScaler().fit(Ctr)          # fit on training data only
    Xtr = sc.transform(Ctr)[..., None]
    Xte = sc.transform(Cte)[..., None]

    model = build_model(Xtr.shape[1], n_classes=5)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, ytr, epochs=a.epochs, batch_size=a.batch_size, verbose=2)

    res = evaluate(yte, model.predict(Xte), n_classes=5)
    res.update(seed=a.seed, features=a.features)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print({k: v for k, v in res.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
