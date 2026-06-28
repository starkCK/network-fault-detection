"""
train.py — fit an Isolation Forest + a tiny autoencoder, ensemble them, and
evaluate honestly against NAB's labeled windows.

Design choices (the interview talking points):
  * Semi-supervised setup: both models are fit on an anomaly-free WARM-UP window
    (first TRAIN_FRAC of each series), then score the full stream. They never
    see a labeled anomaly during training.
  * Two complementary detectors:
      - Isolation Forest: density/distance based, catches global point anomalies.
      - Autoencoder (3-layer MLP): flags points it cannot reconstruct, catches
        contextual anomalies. They fail differently.
  * Ensemble = element-wise MAX of each detector's rank-percentile score, i.e.
    "alert if EITHER detector is alarmed" (a union). On this corpus that beats
    naive score-averaging, which the weaker detector dilutes.
  * Evaluation matches how NAB labels actually work. Labels are generous WINDOWS
    around each fault (~10% of all points are "inside" a window), but the real
    fault is a sharp event; NAB counts a detection anywhere in the window as a
    hit. So the honest primary metrics are event-level:
      - Window detection rate: % of labeled fault windows with >=1 alert (recall
        over faults).
      - False alerts/day: alerts landing outside any window (the ops cost).
    We also report threshold-free point-wise PR-AUC / ROC-AUC for ranking
    quality (PR-AUC looks low precisely because the padded windows are mostly
    normal-looking points -- a caveat, not a failure).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from data_prep import FEATURES, SERIES, prepare

SEED = 7
TRAIN_FRAC = 0.15     # warm-up window assumed anomaly-free; used to fit models
FLAG_RATE = 0.01      # operating point: flag the top 1% of scores (label-free)
OUT_DIR = Path(__file__).parent / "outputs"

np.random.seed(SEED)
torch.manual_seed(SEED)


# --- tiny autoencoder -------------------------------------------------------
class AE(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 8), nn.ReLU(),
            nn.Linear(8, 3), nn.ReLU(),       # 3-dim bottleneck
            nn.Linear(3, 8), nn.ReLU(),
            nn.Linear(8, d_in),
        )

    def forward(self, x):
        return self.net(x)


def ae_scores(X_train: np.ndarray, X_all: np.ndarray, epochs: int = 150) -> np.ndarray:
    """Train on warm-up rows, return per-row reconstruction error on the full series."""
    Xtr = torch.tensor(X_train, dtype=torch.float32)
    Xall = torch.tensor(X_all, dtype=torch.float32)
    model = AE(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(Xtr), Xtr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        err = ((model(Xall) - Xall) ** 2).mean(dim=1).numpy()
    return err


# --- helpers ----------------------------------------------------------------
def pct_rank(s: np.ndarray) -> np.ndarray:
    """Map raw scores to [0,1] rank-percentiles (scale-free, robust)."""
    return pd.Series(s).rank(pct=True).to_numpy()


def evaluate(df: pd.DataFrame, score: np.ndarray, flag_rate: float) -> dict:
    """Event-level metrics (window hits, false alerts) + threshold-free AUCs."""
    y = df["label"].to_numpy()
    ts = df["timestamp"]
    thr = np.quantile(score, 1 - flag_rate)
    alert = score >= thr

    # Window-level recall: a labeled window is "hit" if >=1 alert fires inside it.
    # We rebuild windows from contiguous runs of label==1 (set in data_prep).
    boundaries = np.flatnonzero(np.diff(np.concatenate(([0], y, [0]))))
    spans = boundaries.reshape(-1, 2)          # [start, end) index pairs of each window
    n_windows = len(spans)
    n_hits = sum(int(alert[a:b].any()) for a, b in spans)

    false_alerts = int((alert & (y == 0)).sum())
    days = max((ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86400.0, 1e-9)
    return {
        "n_windows": n_windows,
        "n_hits": n_hits,
        "false_alerts": false_alerts,
        "days": days,
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
    }


# --- per-series pipeline ----------------------------------------------------
def run_series(name: str) -> tuple[pd.DataFrame, list[dict]]:
    df = prepare(name)
    X = df[FEATURES].to_numpy(dtype=float)

    n_train = int(len(df) * TRAIN_FRAC)
    scaler = StandardScaler().fit(X[:n_train])      # fit on warm-up only -> no leakage
    Xs = scaler.transform(X)

    iforest = IsolationForest(n_estimators=200, random_state=SEED)
    iforest.fit(Xs[:n_train])
    iso_raw = -iforest.score_samples(Xs)            # higher = more anomalous
    ae_raw = ae_scores(Xs[:n_train], Xs)

    iso_s, ae_s = pct_rank(iso_raw), pct_rank(ae_raw)
    ens = np.maximum(iso_s, ae_s)               # union: alert if EITHER fires

    rows = []
    for model_name, score in [("IsolationForest", iso_s), ("Autoencoder", ae_s), ("Ensemble", ens)]:
        m = evaluate(df, score, FLAG_RATE)
        m.update(series=name, model=model_name)
        rows.append(m)

    thr = np.quantile(ens, 1 - FLAG_RATE)
    scored = df[["timestamp", "value", "label"]].copy()
    scored["iso_score"], scored["ae_score"], scored["score"] = iso_s, ae_s, ens
    scored["alert"] = (ens >= thr).astype(int)
    return scored, rows


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    all_rows = []
    for name in SERIES:
        scored, rows = run_series(name)
        scored.to_csv(OUT_DIR / f"scores_{name}.csv", index=False)
        all_rows.extend(rows)
        print(f"  scored {name}")

    res = pd.DataFrame(all_rows)
    res.to_csv(OUT_DIR / "metrics_per_series.csv", index=False)

    # Aggregate across series -> the headline numbers for the README.
    order = ["IsolationForest", "Autoencoder", "Ensemble"]
    g = res.groupby("model")
    agg = pd.DataFrame({
        "window_recall": g["n_hits"].sum() / g["n_windows"].sum(),
        "false_alerts_per_day": g["false_alerts"].sum() / g["days"].sum(),
        "pr_auc": g["pr_auc"].mean(),
        "roc_auc": g["roc_auc"].mean(),
    }).reindex(order)
    agg.to_csv(OUT_DIR / "metrics.csv")
    n_win = int(res.groupby("model")["n_windows"].sum().iloc[0])

    md = [f"_Operating point: flag the top {FLAG_RATE:.0%} of scores. "
          f"{len(SERIES)} EC2 telemetry series (CPU + network), "
          f"{n_win} labeled fault windows total._",
          "",
          "| Model | Window detection rate | False alerts / day | PR-AUC | ROC-AUC |",
          "|---|---|---|---|---|"]
    for model, r in agg.iterrows():
        md.append(f"| {model} | {r.window_recall:.0%} | {r.false_alerts_per_day:.1f} | "
                  f"{r.pr_auc:.2f} | {r.roc_auc:.2f} |")
    table = "\n".join(md)
    (OUT_DIR / "metrics.md").write_text(table + "\n", encoding="utf-8")

    print(f"\nAggregate over {len(SERIES)} series:\n")
    print(table)
    best = agg.loc["Ensemble"]
    print(f"\nHeadline: ensemble catches {best.window_recall:.0%} of the {n_win} "
          f"fault windows at {best.false_alerts_per_day:.1f} false alerts/day "
          f"(point-wise PR-AUC {best.pr_auc:.2f}).")


if __name__ == "__main__":
    main()
