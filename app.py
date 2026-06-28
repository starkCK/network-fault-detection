"""
app.py — Streamlit "NOC monitor" that replays a telemetry series like a live
stream and raises alerts when the anomaly score crosses your alert budget.

Run:  streamlit run app.py   (after `python train.py` has written outputs/)
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

OUT_DIR = Path(__file__).parent / "outputs"

st.set_page_config(page_title="Network Fault Detection", layout="wide")
st.title("🛰️ Network Fault Detection — live telemetry monitor")
st.caption("Isolation Forest + autoencoder ensemble scoring real EC2 server metrics (NAB). "
           "Shaded bands = ground-truth fault windows; red markers = model alerts.")

files = sorted(OUT_DIR.glob("scores_*.csv"))
if not files:
    st.error("No scored series found. Run `python train.py` first.")
    st.stop()

names = [f.stem.replace("scores_", "") for f in files]
series = st.sidebar.selectbox("Telemetry series", names)
flag_pct = st.sidebar.slider("Alert budget — flag top % of scores", 0.5, 5.0, 1.0, 0.5)
speed = st.sidebar.slider("Replay speed (points/sec)", 10, 300, 80)
visible = st.sidebar.slider("Visible window (points)", 100, 1000, 400, 50)
replay = st.sidebar.button("▶  Replay stream")

df = pd.read_csv(OUT_DIR / f"scores_{series}.csv", parse_dates=["timestamp"])
thr = df["score"].quantile(1 - flag_pct / 100)
df["alert"] = (df["score"] >= thr).astype(int)


def label_spans(mask: np.ndarray):
    """Index pairs [a, b) of contiguous True runs (used to shade fault windows)."""
    b = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return b.reshape(-1, 2)


def draw(upto: int):
    """Render the telemetry window ending at row `upto`."""
    lo = max(0, upto - visible)
    view = df.iloc[lo:upto + 1]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(view["timestamp"], view["value"], lw=1.0, color="#2b8cbe", label="metric")

    for a, b in label_spans(view["label"].to_numpy()):       # ground-truth faults
        ax.axvspan(view["timestamp"].iloc[a], view["timestamp"].iloc[min(b, len(view) - 1)],
                   color="orange", alpha=0.15)
    al = view[view["alert"] == 1]                            # model alerts
    ax.scatter(al["timestamp"], al["value"], color="red", s=22, zorder=5, label="alert")

    ax.set_ylabel("value"); ax.legend(loc="upper left", fontsize=8)
    ax.margins(x=0)
    st.pyplot(fig); plt.close(fig)


# --- top status row ---------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
chart_box = st.empty()


def status(upto: int):
    row = df.iloc[upto]
    health = int(round(100 * (1 - row["score"])))           # 100 = calm, 0 = max anomaly
    alarmed = bool(row["alert"])
    c1.metric("Current value", f"{row['value']:.1f}")
    c2.metric("Anomaly score", f"{row['score']:.2f}")
    c3.metric("System health", f"{health}%")
    c4.metric("Status", "🔴 ALERT" if alarmed else "🟢 OK")


# --- replay or static view --------------------------------------------------
if replay:
    stride = max(1, len(df) // 500)                          # cap frames for smooth replay
    for i in range(visible, len(df), stride):
        status(i)
        with chart_box.container():
            draw(i)
        time.sleep(stride / speed)
    status(len(df) - 1)
else:
    status(len(df) - 1)
    with chart_box.container():
        draw(len(df) - 1)
    st.info("Adjust the alert budget in the sidebar, then press **▶ Replay stream** "
            "to watch the detector score the series point by point.")
