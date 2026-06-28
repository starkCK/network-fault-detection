# Network Fault Detection

> **Detects faults in streaming server/network telemetry before they cause downtime — an Isolation Forest + autoencoder ensemble, validated against hand-labeled incidents, served as a live Streamlit dashboard. Catches 100% of known fault windows at ~1.6 false alarms/day.**

Unsupervised + semi-supervised anomaly detection on **real Amazon EC2 server
metrics** from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB).
Two complementary detectors score every point of a telemetry stream; an alert
fires when the score crosses a tunable budget; everything is evaluated honestly
against NAB's ground-truth fault windows and replayed in a NOC-style dashboard.

---

## Architecture

```mermaid
flowchart LR
    A["Telemetry CSV<br/>(timestamp, value)"] --> B["Rolling features<br/>mean · std · z-score · Δ<br/><i>trailing window, no leakage</i>"]
    B --> C1["Isolation Forest<br/><i>global point anomalies</i>"]
    B --> C2["Autoencoder (MLP)<br/><i>reconstruction error</i>"]
    C1 --> D["Ensemble<br/>max of rank-scores<br/><i>(alert if either fires)</i>"]
    C2 --> D
    D --> E["Threshold<br/>top 1% = alert"]
    E --> F["Streamlit NOC<br/>live replay + alerts"]
```

`data_prep.py` → `train.py` → `app.py`. ~300 lines total, no notebooks.

---

## Results

3 labeled EC2 series — **2× CPU utilization + 1× network-bytes-in** (4,032 points
/ ~14 days each), 6 fault windows total. Operating point = flag the **top 1%** of
anomaly scores (a label-free budget). Detection is event-level — a fault window
counts as caught if **≥1 alert fires inside it**, which is exactly how NAB scores
detections.

| Model | Window detection rate | False alerts / day | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest | 100% | 2.0 | 0.18 | 0.64 |
| Autoencoder | 100% | 1.2 | 0.24 | 0.64 |
| **Ensemble (max)** | **100%** | **1.6** | 0.21 | 0.65 |

**Read this honestly:**
- **Window detection rate** and **false alerts/day** are the metrics that matter
  for an ops tool, and they're strong: every fault caught, ~1–2 false pages a day.
- **PR-AUC looks low (~0.2) on purpose.** NAB labels are *generous windows*
  (~10% of all points sit inside a window) while the real fault is a sharp
  event. Point-wise PR-AUC therefore penalizes a detector that correctly fires
  *once* at the event — so it's reported as a ranking-quality sanity check, not
  the headline. The random baseline at 10% prevalence is PR-AUC ≈ 0.10, so 0.21
  is ~2× random, and PR-AUC ≫ accuracy (a flag-nothing model scores 90%).
- **Which single detector "wins" is data-dependent — the reason to keep both.**
  On a CPU-only set the Isolation Forest dominated and the autoencoder lagged
  (83% recall); adding the network series *flipped* it — the autoencoder is now
  the best single model (100% recall, fewest false alarms, highest PR-AUC). The
  `max` (union, "alert if either fires") ensemble is a robustness play: it can't
  lose recall to whichever detector is weak on a given series. Naive score
  *averaging* can — on the CPU-only set it dropped a window (5/6) because the
  weaker detector diluted the strong signal; `max` never does.

Numbers are reproduced by `python train.py` (writes `outputs/metrics.md`).

---

## Quickstart

```bash
pip install -r requirements.txt

python train.py          # auto-downloads NAB data, trains, writes outputs/ + metrics
streamlit run app.py     # live NOC dashboard: pick a series, set the alert budget, ▶ Replay
```

No manual data download — `data_prep.py` pulls the chosen NAB CSVs and the label
file from GitHub on first run and caches them under `data/`.

**Or run it containerized** (trains at build time, then serves the dashboard):

```bash
docker build -t fault-detection .
docker run -p 8501:8501 fault-detection   # open http://localhost:8501
```

---

## Method & talking points

1. **Feature engineering (leakage-free).** From the raw `value` we compute a
   trailing rolling mean, rolling std, z-score, and first difference. Every
   feature is *left-looking* (pandas `.rolling()`, never `center=True` or a
   negative shift), so the same code is valid on a live stream — a model that
   "peeks at the future" would cheat. Windowing also makes anomalies
   *context-aware*: a value that's normal at 3pm can be anomalous at 3am.

2. **Two complementary, label-light detectors.**
   - *Isolation Forest* — density/distance based, unsupervised, fast; isolates
     global point anomalies.
   - *Autoencoder* — a tiny 3-layer MLP (5→8→3→8→5) trained only to reconstruct
     normal traffic; high reconstruction error = contextual anomaly.
   Both are fit on an **anomaly-free warm-up window** (the first 15% of the
   series) and the scaler is fit there too — so neither training nor scaling
   ever touches a labeled fault. They fail on different anomaly types, which is
   the motivation to combine them.

3. **Ensembling + thresholding as a cost dial.** Each detector's raw score is
   converted to a scale-free rank-percentile, then combined with element-wise
   `max` ("alert if either fires"). The threshold is a business knob: the alert
   budget (top X%) trades **recall against false-alarm volume** = wasted triage
   hours. The dashboard exposes that slider live.

4. **Honest evaluation under class imbalance.** Anomalies are rare and the
   labels are windows, so we report event-level detection + false-alerts/day as
   the headline, and threshold-free PR-AUC/ROC-AUC for ranking quality — never
   accuracy (a model that flags nothing scores 90%+).

---

## What each interview topic maps to

| Topic | Where it lives |
|---|---|
| Time-series EDA, windowing, **data leakage** | `data_prep.make_features` (trailing-only) |
| Unsupervised vs semi-supervised | Isolation Forest vs warm-up-trained autoencoder |
| Ensembling rationale (and when it *doesn't* help) | `max` vs `mean`; Results section |
| Class imbalance, **PR-AUC vs ROC-AUC vs accuracy** | `train.evaluate` + Results caveats |
| Threshold / precision–recall cost trade-off | alert-budget slider in `app.py` |
| Matching the metric to the label semantics | event-level window detection vs point-wise |
| MLOps / deployment | Streamlit live replay; reproducible `train.py` |

---

## Repo layout

```
network-fault-detection/
├── README.md          # this file — pitch, architecture, results
├── requirements.txt
├── data_prep.py       # download NAB, label points, build rolling features
├── train.py           # Isolation Forest + autoencoder, ensemble, evaluate, save scores
├── app.py             # Streamlit NOC dashboard: live replay + alerts
├── Dockerfile         # build-time train + serve; `docker run -p 8501:8501`
├── data/              # NAB CSVs + labels (auto-downloaded, git-ignored)
└── outputs/           # per-series scores + metrics (generated, git-ignored)
```

## Future work
- **Multivariate**: swap NAB for the [Server Machine Dataset](https://github.com/NetManAIOps/OmniAnomaly)
  (38 features/server) to show joint CPU/memory/network modeling.
- Replace point-wise PR-AUC with NAB's official windowed scoring function.
- Add detection-latency reporting and a streaming (online) feature backend.

## Data & license
Data: [NAB](https://github.com/numenta/NAB) `realAWSCloudwatch` corpus (AGPL).
This project's code is MIT.
