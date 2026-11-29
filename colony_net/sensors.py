"""Real sensor time series from the public UCR/UEA time-series archive.

Downloaded once into data/sensors/ (git-ignored) from the sktime project's copy.

  BasicMotions     smartwatch accelerometer + gyroscope (6 channels), 4 activities
  GunPoint         hand position while drawing a gun or pointing, 2 classes
  PLAID            current drawn by household appliances, 11 appliance types
  ACSF1            power consumption of appliances, 10 types
  ItalyPowerDemand electricity demand over a day, 2 classes (winter/summer)

Every series is turned into a fixed-length vector: each channel is resampled to
`length` points and standardised, then channels are joined.
"""
import os
import urllib.request

import numpy as np

DIR = os.path.join(os.path.dirname(__file__), "data", "sensors")
BASE = "https://raw.githubusercontent.com/sktime/sktime/main/sktime/datasets/data/{n}/{n}_{s}.ts"
NAMES = ["BasicMotions", "GunPoint", "PLAID", "ACSF1", "ItalyPowerDemand"]


def _fetch(name, split):
    path = os.path.join(DIR, f"{name}_{split}.ts")
    if not os.path.exists(path):
        os.makedirs(DIR, exist_ok=True)
        urllib.request.urlretrieve(BASE.format(n=name, s=split), path)
    return path


def _parse(path):
    series, labels, started = [], [], False
    for line in open(path):
        line = line.strip()
        if not started:
            started = line.lower() == "@data"
            continue
        if not line:
            continue
        parts = line.split(":")
        labels.append(parts[-1])
        series.append([np.array([np.nan if v == "?" else float(v) for v in ch.split(",")]) for ch in parts[:-1]])
    return series, labels


def _resample(ch, length):
    ch = ch[~np.isnan(ch)]
    out = np.interp(np.linspace(0, len(ch) - 1, length), np.arange(len(ch)), ch)
    sd = out.std()
    return (out - out.mean()) / (sd if sd > 1e-8 else 1.0)


def load(name, length=64):
    """Returns X (samples x features), Y (int labels), and the class names."""
    series, labels = [], []
    for split in ("TRAIN", "TEST"):
        s, l = _parse(_fetch(name, split))
        series += s
        labels += l
    X = np.array([np.concatenate([_resample(ch, length) for ch in s]) for s in series], dtype=float)
    classes = sorted(set(labels))
    Y = np.array([classes.index(l) for l in labels])
    return X, Y, classes
