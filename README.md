# ⚡ Telangana Load Forecast — Hybrid SARIMA + LSTM

> District-level monthly electricity load prediction for **20 Telangana districts** using a residual-learning hybrid of SARIMA statistical models and LSTM neural networks.

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-0.14-green)](https://statsmodels.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Median MAPE](https://img.shields.io/badge/Median%20MAPE-6.65%25-brightgreen)](#results)
[![Districts](https://img.shields.io/badge/Districts%20Good%2FExcellent-14%2F17%20%2882%25%29-brightgreen)](#results)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Execution Order](#execution-order)
- [Module Reference](#module-reference)
- [Enterprise Features](#enterprise-features)
- [Dashboard](#dashboard)
- [Deployment](#deployment)
- [Key Fixes and Contributions](#key-fixes-and-contributions)
- [References](#references)

---

## Overview

This project builds a **production-ready hybrid forecasting system** for monthly electricity load prediction across the 20 districts operated by TSSPDCL and TSNPDCL in Telangana, India.

The system follows a **residual-learning paradigm**:

```
SARIMA  →  captures trend + seasonality (deterministic)
LSTM    →  learns the nonlinear residuals only
Hybrid  →  SARIMA forecast + weighted LSTM correction
```

After three rounds of debugging and improvement, the system achieves:

| Metric | Value |
|--------|-------|
| Median MAPE | **6.65%** |
| Districts evaluated | **17 / 20** |
| Good or Excellent | **14 / 17 (82%)** |
| Best result | **Vikarabad — 0.07% MAPE** |
| Best R² | **Secunderabad — 0.999** |
| Biggest improvement | **Hyderabad South: 220.27% → 4.46%** |

---

## Architecture

```
Raw CSV
  │
  ▼
data_loader.py ──── plausibility cap (unit-mismatch detection)
  │
  ▼
preprocessing.py ── IQR + seasonal z-score anomaly cleaning
  │                  linear interpolation of flagged months
  ▼
sarima_model.py ─── anomaly-clean series before fitting
  │                  AIC search: 6 configs (stable) / 12 (drift)
  │                  seasonal order: (1,1,1,12) or (0,1,1,12)
  │
  ├── models/sarima/{area}.pkl
  └── models/sarima/{area}_residuals.csv
        │
        ▼
lstm_model.py ────── center residuals (subtract mean)
  │                   MinMaxScaler(0,1)  ← critical: NOT (-1,1)
  │                   window=12, LSTM(32)-Dropout(0.1)-Dense(1)
  │                   EarlyStopping(patience=15)
  │
  ├── models/lstm/{area}.h5
  └── scalers/{area}_scaler.pkl  ← stores (scaler, residual_mean)
        │
        ▼
hybrid_model.py ──── ρ = σ_residual / μ_SARIMA  (relative volatility)
  │                   if ρ ≥ 0.50 → SARIMA only (fallback)
  │                   else        → SARIMA + w × LSTM_correction
  │                   clip predictions to [0,1] before inverse_transform
  │                   bound output to [0.5×SARIMA, 1.5×SARIMA]
  │
  ▼
batch_backtest.py ── held-out last 12 months per district
  │                   sanity check before metrics
  │                   SARIMA fallback if hybrid overflows
  └── reports/batch_metrics_with_r2.csv
```

### Weight schedule

| Relative Volatility (ρ) | LSTM Weight | Meaning |
|------------------------|-------------|---------|
| ρ < 0.05 | 0.35 | Clean series — high LSTM influence |
| 0.05 ≤ ρ < 0.15 | 0.20 | Stable with some variability |
| 0.15 ≤ ρ < 0.30 | 0.10 | Moderate noise |
| 0.30 ≤ ρ < 0.50 | 0.04 | High noise — minimal correction |
| ρ ≥ 0.50 | 0.00 | SARIMA only |

---

## Results

### Per-district evaluation (held-out 12-month window)

| District | MAPE % | RMSE | NRMSE % | R² | Health |
|----------|--------|------|---------|-----|--------|
| Vikarabad | **0.07** | 0.05 | 0.1 | 0.000 | ✅ Excellent |
| Nalgonda | **0.65** | 43.27 | 0.7 | -8.051 | ✅ Excellent |
| Secunderabad | **0.74** | 1.19 | 0.7 | **0.999** | ✅ Excellent |
| Medchal | 0.88 | 5.65 | 1.0 | -4.102 | ✅ Excellent |
| Gadwal | 1.84 | 2.15 | 3.2 | 0.000 | ✅ Excellent |
| Habsiguda | 2.07 | 3.42 | 3.1 | -4.838 | ✅ Excellent |
| Hyderabad Central | 2.79 | 1.42 | 4.1 | 0.037 | ✅ Excellent |
| Hyderabad South | 4.46 | 40.67 | 26.5 | -0.084 | ✅ Excellent |
| Nagarkurnool | 6.65 | 37.08 | 6.7 | -22.91 | 🟦 Good |
| Yadadri | 6.88 | 551.88 | 8.2 | -18.88 | 🟦 Good |
| Sangareddy | 6.94 | 30.67 | 7.0 | -19.52 | 🟦 Good |
| Cybercity | 8.69 | 5.49 | 9.5 | 0.000 | 🟦 Good |
| Siddipet | 10.51 | 90.21 | 10.5 | -10.37 | 🟦 Good |
| Wanaparthy | 11.12 | 52.24 | 11.1 | -11.52 | 🟦 Good |
| Rajendra Nagar | 12.52 | 176.77 | 13.1 | -34.08 | 🟨 Moderate |
| Mahaboobnagar | 15.98 | 93.19 | 16.9 | -145.4 | 🟨 Moderate |
| Saroornagar | 46.38 | 512.63 | 48.3 | -26.32 | 🔴 Needs Review |
| Banjara Hills | — | — | — | — | ⬛ Skipped (unit mismatch) |
| Medak | — | — | — | — | ⬛ Skipped (critical drift) |
| Suryapet | — | — | — | — | ⬛ Skipped (overflow) |

> **Note on negative R²:** Expected on 12-point held-out sets with trending series. R² is statistically unreliable at this sample size — MAPE is the sole health classification signal.

---

## Project Structure

```
Hybrid model/
│
├── data/
│   └── processed/
│       └── monthly_data.csv          ← input: date, area, load (MW)
│
├── src/                              ← all reusable modules
│   ├── __init__.py
│   ├── data_loader.py                ← load CSV + plausibility cap
│   ├── preprocessing.py              ← sort, interpolate, IQR clean
│   ├── sarima_model.py               ← anomaly-aware SARIMA + AIC search
│   ├── lstm_model.py                 ← centered residuals + LSTM training
│   ├── hybrid_model.py               ← relative fallback + weighted combo
│   ├── metrics.py                    ← rmse, mape, nrmse, r2
│   ├── health_classifier.py          ← MAPE → Excellent/Good/Moderate/NR
│   ├── confidence.py                 ← 68%/95% confidence intervals
│   ├── backtesting.py                ← rolling backtest utility
│   ├── model_selector.py             ← SARIMA vs Hybrid comparison helper
│   ├── normalizer.py                 ← StandardScaler helper
│   ├── drift_detector.py             ← rolling window drift detection
│   ├── anomaly_detector.py           ← 3-pass anomaly detection
│   ├── scenario_engine.py            ← 8 built-in what-if scenarios
│   ├── explainability.py             ← 4-component forecast decomposition
│   └── horizon_tracker.py            ← MAPE at 1/3/6/12-month horizons
│
├── models/                           ← generated by training (not in git)
│   ├── sarima/
│   │   ├── {area}.pkl                ← fitted SARIMA result objects
│   │   └── {area}_residuals.csv      ← in-sample residuals
│   └── lstm/
│       └── {area}.h5                 ← Keras LSTM weights
│
├── scalers/                          ← generated by training (not in git)
│   └── {area}_scaler.pkl             ← tuple: (MinMaxScaler, residual_mean)
│
├── reports/                          ← generated by evaluation
│   ├── batch_metrics_with_r2.csv     ← main evaluation output
│   ├── drift_report.json             ← 5 drift-flagged districts
│   ├── anomaly_report.json           ← per-district anomaly counts
│   ├── scenario_report.json          ← 8 scenarios × 20 districts
│   ├── explainability_report.json    ← 4-component breakdown
│   ├── horizon_report.json           ← accuracy at 1/3/6/12 months
│   └── enterprise_summary.csv        ← unified enterprise metrics
│
├── train_sarima.py                   ← runner: train all SARIMA models
├── train_lstm.py                     ← runner: train all LSTM models
├── batch_backtest.py                 ← runner: evaluate all 20 districts
├── evaluate_models.py                ← single-district forecast + CI table
├── auto_model_selection.py           ← per-district SARIMA vs Hybrid
├── enterprise_analysis.py            ← all 5 enterprise modules
├── baseline_comparison.py            ← compare vs naive baseline
│
├── TelanganaForecast_AI_App.html     ← React dashboard (AI-powered)
├── app.py                            ← Gradio app for Hugging Face
├── requirements.txt                  ← Python dependencies
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/telangana-load-forecast.git
cd telangana-load-forecast
```

### 2. Create virtual environment

```bash
# Windows
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your data

Place your CSV file at:
```
data/processed/monthly_data.csv
```

Required columns:
```
date        → monthly timestamp (YYYY-MM-DD)
area        → district name (string)
load        → electricity consumption (MW, float)
```

---

## Execution Order

> ⚠️ **Always delete stale models before retraining.** Old `.pkl` and `.h5` files from a previous run produce incorrect results.

```bash
# Step 0: Delete old models
# Windows
rmdir /s /q models\sarima models\lstm scalers

# Linux / Mac
rm -rf models/sarima models/lstm scalers

# Step 1: Generate drift report (MUST run before train_sarima.py)
python enterprise_analysis.py

# Step 2: Train SARIMA models (reads drift_report.json for extended search)
python train_sarima.py

# Step 3: Train LSTM models on SARIMA residuals
python train_lstm.py

# Step 4: Evaluate all 20 districts
python batch_backtest.py

# Step 5 (optional): Single-district forecast with confidence intervals
# Edit AREA = "Siddipet" at the top of the file first
python evaluate_models.py

# Step 6 (optional): SARIMA vs Hybrid comparison per district
python auto_model_selection.py
```

---

## Module Reference

### Core Pipeline

| File | Class / Function | What it does |
|------|-----------------|--------------|
| `src/data_loader.py` | `load_monthly_data(path)` | Loads CSV, validates schema, caps unit-mismatched districts at 99th pct |
| `src/preprocessing.py` | `preprocess_data(df)` | Sorts, interpolates gaps, adds month/year features |
| `src/sarima_model.py` | `SarimaTrainer.train_area(area, series, is_drift)` | Anomaly-cleans series, AIC search over 6 or 12 configs |
| `src/sarima_model.py` | `SarimaTrainer.load_model(area)` | Loads persisted SARIMA result from pickle |
| `src/lstm_model.py` | `LSTMResidualTrainer.train(residuals, area)` | Centers, scales (0,1), windows, trains LSTM |
| `src/lstm_model.py` | `LSTMResidualTrainer.load(area)` | Returns `(model, scaler, residual_mean)` — **3 values** |
| `src/hybrid_model.py` | `HybridForecaster.forecast(sarima, area, residuals, horizon)` | Relative fallback + dynamic weight + clipped inference |
| `src/metrics.py` | `rmse / mape / r2 / nrmse` | Standard evaluation metrics |
| `src/health_classifier.py` | `classify_area_health(mape, r2)` | Returns Excellent / Good / Moderate / Needs Review |
| `src/confidence.py` | `confidence_intervals(forecast, error_std, level)` | Returns (lower, upper) arrays |

### Enterprise Features

| File | What it produces |
|------|-----------------|
| `src/drift_detector.py` | `drift_report.json` — 5 drift-flagged districts, severity, type |
| `src/anomaly_detector.py` | `anomaly_report.json` — per-district anomaly counts and quality rating |
| `src/scenario_engine.py` | `scenario_report.json` — 8 scenarios × 20 districts |
| `src/explainability.py` | `explainability_report.json` — trend / seasonal / SARIMA-AR / LSTM breakdown |
| `src/horizon_tracker.py` | `horizon_report.json` — MAPE at 1, 3, 6, 12 months + decay curve |

---

## Enterprise Features

### 1. Drift Detection
```bash
# Included in enterprise_analysis.py
# Output: reports/drift_report.json
```
Monitors whether district models are degrading. Divides in-sample residuals into 12-month windows and flags when recent error exceeds baseline + 2σ.

**Results from this project:**
- 🔴 CRITICAL: Medak, Saroornagar
- 🟠 HIGH: Hyderabad South, Rajendra Nagar
- 🟡 MEDIUM: Suryapet

### 2. Anomaly Detection
Three-pass detection: global IQR → seasonal z-score → sustained streak. Found anomalies in all 20 districts. Worst: Mahaboobnagar (20), Saroornagar (19), Yadadri (17).

### 3. Scenario Simulation
8 built-in what-if scenarios applied to any existing forecast without retraining:

| Scenario | Effect |
|----------|--------|
| `industrial_growth` | +15% all months |
| `high_industrial_growth` | +30% all months |
| `festival_demand` | +12% Oct–Jan |
| `summer_peak` | +20% Apr–Jun |
| `efficiency_reduction` | −10% all months |
| `aggressive_solar` | −20% Apr–Sep |
| `climate_stress` | +25% Apr–Sep |
| `demand_collapse` | −30% all months |

### 4. Forecast Explainability
Decomposes each forecast month into four additive components:
- **Trend** — linear regression on trailing 36 months
- **Seasonal** — month-of-year deviation from overall mean
- **SARIMA-AR** — SARIMA forecast minus trend+seasonal
- **LSTM correction** — nonlinear residual adjustment

### 5. Horizon Accuracy Tracker
Evaluates MAPE at h ∈ {1, 3, 6, 12} months. Fits exponential decay `MAPE(h) = a × exp(b×h)`. Reports the **confidence half-life** — the horizon where accuracy halves.

**Finding:** 10 of 17 districts have reliable horizon (MAPE ≤ 10%) of only 3–6 months.

---

## Dashboard

### Option A — Static dashboard (no server needed)

Open `TelanganaForecast_AI_App.html` directly in any browser. All 17 district metrics are embedded — no CSV needed. For AI-powered insights, add your Anthropic API key in the browser console:

```javascript
window.ANTHROPIC_KEY = "sk-ant-your-key-here"
```

**Deploy to Netlify** (60 seconds, free, permanent URL):
1. Go to [app.netlify.com](https://app.netlify.com)
2. Drag `TelanganaForecast_AI_App.html` onto the dashboard
3. Done — live at `https://your-project.netlify.app`

### Option B — Gradio app on Hugging Face

See [deployment section](#deployment) below.

---

## Deployment

### Hugging Face Spaces (live Python inference)

```bash
# 1. Install git-lfs for large model files
git lfs install

# 2. Clone your HF Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/telangana-forecast
cd telangana-forecast

# 3. Track binary model files
git lfs track "*.pkl"
git lfs track "*.h5"
git add .gitattributes

# 4. Copy project files
cp -r /path/to/project/* .

# 5. Push
git add .
git commit -m "Deploy Telangana SARIMA+LSTM forecast"
git push
```

The Space will automatically build using `app.py` as the entry point. First build takes ~5 minutes (TensorFlow install). Subsequent builds are cached.

**Prevent sleep during presentation:**
```
Register at uptimerobot.com → Add HTTPS monitor → your HF Space URL → every 5 minutes
```

### Environment variables (if needed)

```bash
# Set in HF Space settings → Variables and secrets
ANTHROPIC_API_KEY=sk-ant-your-key
```

---

## Key Fixes and Contributions

Three bugs found and fixed that are not documented in any prior hybrid SARIMA-LSTM paper:

### 1. MinMaxScaler (-1,1) Overflow
**Problem:** `MinMaxScaler(feature_range=(-1,1))` causes `inverse_transform` to extrapolate without bound when iterative LSTM inference values drift outside the training distribution.

**Evidence:** Suryapet RMSE = 3×10⁷¹, Medak RMSE = 8×10¹²²

**Fix:** `MinMaxScaler(feature_range=(0,1))` + `np.clip(pred, 0.0, 1.0)` before each `inverse_transform` in the inference loop.

```python
# lstm_model.py — the critical fix
scaler = MinMaxScaler(feature_range=(0, 1))  # NOT (-1, 1)

# hybrid_model.py — inference loop clip
pred = float(np.clip(pred, 0.0, 1.0))  # before inverse_transform
```

### 2. Anomaly-Aware SARIMA Training
**Problem:** SARIMA trained on raw corrupted data learns incorrect seasonal means. With 10–20 anomalous months per district, residuals are large and irregular, making LSTM training ineffective.

**Fix:** Two-pass anomaly detection (IQR + seasonal z-score) → linear interpolation → **then** SARIMA fitting.

```python
# sarima_model.py
def _clean_series_anomalies(self, series):
    # Global IQR pass (multiplier 2.0, not standard 1.5)
    # Seasonal z-score pass (3σ per calendar month)
    # Linear interpolation of flagged values
```

### 3. Relative Volatility Fallback
**Problem:** Absolute threshold (`residual_std > 200`) fires for every large-scale district where residual magnitude is large but proportionally small. LSTM contribution was incorrectly suppressed for Hyderabad South, Nalgonda, etc.

**Fix:** Relative threshold `ρ = σ_residual / μ_|SARIMA| > 0.50`

```python
# hybrid_model.py
relative_vol = residual_std / (np.mean(np.abs(sarima_forecast)) or 1.0)
if relative_vol > 0.50:
    return sarima_forecast  # fallback
```

---

## References

1. Siami-Namini et al., "A Comparison of ARIMA and LSTM," IEEE ICDMW, 2018
2. Elsaraiti & Merabet, "Comparative Analysis of ARIMA and LSTM," Energies, 2021
3. Bouktif et al., "Optimal Deep Learning LSTM for Load Forecasting," Energies, 2018
4. Kong et al., "Short-Term Residential Load Forecasting Using LSTM," IEEE Trans. Smart Grid, 2019
5. Muzaffar & Afshari, "Short-Term Load Forecasts Using LSTM," Energy Procedia, 2019
6. Fekri et al., "Deep Learning for Load Forecasting with Smart Meter Data," Appl. Energy, 2021
7. Bilgili & Pinar, "Electricity Consumption Forecasting Using LSTM and SARIMA," Energy, 2023
8. Kim & Cho, "Predicting Residential Energy Consumption Using CNN-LSTM," Energy, 2019
9. Hassan et al., "Deep Learning-Driven Hybrid Model for Load Forecasting," Sci. Rep., 2024
10. Lago et al., "Forecasting Spot Electricity Prices: Deep Learning," Appl. Energy, 2018
11. Shin & Woo, "National-Scale Electricity Peak Load Forecasting," arXiv, 2021
12. Arslan, "Hybrid LSTM+Prophet for Energy Consumption," PeerJ Comput. Sci., 2022
13. Singh, "Hybrid SARIMA-LSTM for Energy Availability Forecasting," SSRN, 2025
14. Sajjad et al., "CNN-GRU Hybrid for Residential Load Forecasting," IEEE Access, 2020
15. Rahman et al., "Time-Series and Deep Learning for Renewable Energy," Discov. Sustain., 2025
16. Toubeau et al., "Multivariate Probabilistic Forecasting for Power Markets," IEEE Trans. Power Syst., 2019
17. Guo et al., "Deep Learning for Power Load and Probability Density Forecasting," Energy, 2018
18. Pallonetto et al., "Demand Response Algorithms for Smart-Grid Buildings," Appl. Energy, 2019
19. Shirzadi et al., "Medium-Term Regional Load Forecasting," Designs, 2021
20. Dubey et al., "Study and Analysis of SARIMA and LSTM," Sustain. Energy Technol. Assess., 2021
21. Hyndman & Khandakar, "Automatic Time Series Forecasting," J. Stat. Softw., 2008
22. Hyndman & Athanasopoulos, Forecasting: Principles and Practice, OTexts, 2021
23. Christ et al., "tsfresh: Time Series Feature Extraction," Neurocomputing, 2018

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{saira2025telangana,
  title   = {Hybrid SARIMA-LSTM Framework for District-Level Electricity
             Load Prediction: A Case Study of Telangana, India},
  author  = {Saira},
  year    = {2025},
  url     = {https://github.com/YOUR_USERNAME/telangana-load-forecast}
}
```

---

<div align="center">
  Made with ❤️ for Telangana's power grid &nbsp;|&nbsp;
  Department of Computer Science and Engineering
</div>
# SARIMA
