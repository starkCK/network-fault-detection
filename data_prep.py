"""
data_prep.py — load NAB telemetry + labels, build leakage-free rolling features.

NAB = Numenta Anomaly Benchmark. We use the `realAWSCloudwatch` corpus: real
Amazon EC2 server metrics (CPU / network) with hand-labeled anomaly *windows*.

This module does three jobs:
  1. download_nab()   -> fetch the chosen CSVs + the label file (once, cached)
  2. load_series()    -> read one CSV, attach a per-point 0/1 anomaly label
  3. make_features()  -> rolling mean / std / z-score / delta, TRAILING only

Leakage note: every feature is computed from a *trailing* window (pandas
.rolling() is left-looking; we never use center=True or .shift(-k)). At time t
a feature sees values up to and including t and nothing from the future, so the
same code is valid in a live stream.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# --- config -----------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
RAW_BASE = "https://raw.githubusercontent.com/numenta/NAB/master"
LABELS_URL = f"{RAW_BASE}/labels/combined_windows.json"

# Two CPU series + one network-bytes series, for metric variety (each has 2
# labeled anomaly windows). Add/swap freely; any key under realAWSCloudwatch/
# in combined_windows.json works.
SERIES = [
    "ec2_cpu_utilization_24ae8d",
    "ec2_cpu_utilization_53ea38",
    "ec2_network_in_5abac7",
]

WINDOW = 24          # rolling-feature window length (samples; 5-min data -> 2h)
FEATURES = ["value", "roll_mean", "roll_std", "zscore", "delta"]


# --- download ---------------------------------------------------------------
def download_nab(series: list[str] = SERIES, data_dir: Path = DATA_DIR) -> None:
    """Fetch the label file and each series CSV into ./data (skips if present)."""
    raw_dir = data_dir / "realAWSCloudwatch"
    raw_dir.mkdir(parents=True, exist_ok=True)

    labels_path = data_dir / "combined_windows.json"
    if not labels_path.exists():
        print(f"  downloading labels -> {labels_path.name}")
        urllib.request.urlretrieve(LABELS_URL, labels_path)

    for name in series:
        dst = raw_dir / f"{name}.csv"
        if dst.exists():
            continue
        url = f"{RAW_BASE}/data/realAWSCloudwatch/{name}.csv"
        print(f"  downloading {name}.csv")
        urllib.request.urlretrieve(url, dst)


def load_labels(data_dir: Path = DATA_DIR) -> dict:
    with open(data_dir / "combined_windows.json") as f:
        return json.load(f)


# --- load + label -----------------------------------------------------------
def load_series(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read one series, attach a per-point `label` (1 inside any anomaly window)."""
    df = pd.read_csv(data_dir / "realAWSCloudwatch" / f"{name}.csv",
                     parse_dates=["timestamp"]).sort_values("timestamp")
    df = df.reset_index(drop=True)

    windows = load_labels(data_dir).get(f"realAWSCloudwatch/{name}.csv", [])
    df["label"] = 0
    for start, end in windows:
        mask = (df["timestamp"] >= pd.Timestamp(start)) & (df["timestamp"] <= pd.Timestamp(end))
        df.loc[mask, "label"] = 1
    return df


# --- features ---------------------------------------------------------------
def make_features(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Add trailing rolling features. No future information is ever used."""
    roll = df["value"].rolling(window, min_periods=1)
    df["roll_mean"] = roll.mean()
    df["roll_std"] = roll.std().fillna(0.0)
    df["zscore"] = ((df["value"] - df["roll_mean"]) /
                    df["roll_std"].replace(0.0, np.nan)).fillna(0.0)
    df["delta"] = df["value"].diff().fillna(0.0)
    return df


def prepare(name: str, window: int = WINDOW, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Full pipeline for one series: download (if needed) -> load -> label -> features."""
    download_nab([name], data_dir)
    return make_features(load_series(name, data_dir), window)


if __name__ == "__main__":
    download_nab()
    for s in SERIES:
        d = prepare(s)
        print(f"{s:32s} rows={len(d):5d}  anomalies={int(d.label.sum()):4d} "
              f"({100*d.label.mean():.1f}%)")
