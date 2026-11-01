# Bank Nifty Return Prediction (Project Id 20)

Mini-project for MLBD, PES University. Predicts the Nifty Bank index return (%) and compares five
frameworks on the same data, split and metrics: **XGBoost, Keras, PyTorch with fastai,
PyTorch with TabNet, PyTorch Lightning**. A LIME layer explains the XGBoost model.

> Note on Lightning Flash: Flash is archived, so plain PyTorch Lightning (which Flash is built on) is used.

## Data
Historical daily prices from Yahoo Finance (`yfinance`) for `^NSEBANK` and its 14 constituent banks
(HDFC Bank, ICICI Bank, Kotak, Axis, SBI, IndusInd, Bank of Baroda, PNB, Federal, IDFC First, AU SFB,
Canara, Union Bank, Yes Bank), from 2015-01-01. Schema: `symbol, stock, ticker, price_date, open, high,
low, close, volume, dividends`. The data is downloaded automatically on the first run
(`data/raw_prices.csv`, not committed).

## Two prediction setups
| Mode | Target | What it is |
|---|---|---|
| `next_day` | Index return on day t+1 | A genuine forecast. Uses only information up to day t. |
| `same_day` | Index return on day t | Constituent banks' returns today -> index return today. A decomposition (the index is a weighted sum of these stocks), **not** a forecast. |

## Setup and run
```
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt

python eda.py                      # EDA plots -> figures/
python train_models.py same_day    # results_same_day.csv, figures/
python train_models.py next_day    # results_next_day.csv, figures/
python lime_explain.py same_day    # LIME explanations -> figures/lime_*.png
python lime_explain.py next_day
```
Each framework runs in its own process (TensorFlow and PyTorch can clash when loaded together).

## Method
- Features: lagged returns, rolling mean/volatility (5/10/20), RSI-14, MACD, high-low range, gap,
  distance from 50-day MA, day of week, plus constituent breadth, dispersion, mean return, volume surge
  and the HDFC/ICICI/SBI returns.
- Chronological 70/15/15 train/validation/test split (no shuffling). `StandardScaler` fit on train only.
- Early stopping on the validation set for XGBoost, Keras, TabNet and Lightning; fastai uses `fit_one_cycle`.
- Metrics: RMSE, MAE, R2, directional accuracy, training time. Reference rows: train-mean baseline and Ridge.

## Results (single run, seed 42)
See `results/`. Test set, same_day (train 1351 / val 290 / test 290):

| Model | RMSE | MAE | R2 | Dir. acc. % |
|---|---|---|---|---|
| Baseline (train mean) | 1.018 | 0.706 | -0.003 | 52.4 |
| Ridge | 0.226 | 0.161 | 0.951 | 92.4 |
| XGBoost | 0.239 | 0.169 | 0.945 | 93.1 |
| Keras MLP | 0.229 | 0.163 | 0.949 | 92.1 |
| fastai | 0.238 | 0.171 | 0.945 | 92.4 |
| TabNet | 0.265 | 0.183 | 0.932 | 91.7 |
| PyTorch Lightning | 0.219 | 0.155 | 0.953 | 93.1 |

next_day (train 2006 / val 430 / test 431):

| Model | RMSE | MAE | R2 | Dir. acc. % |
|---|---|---|---|---|
| Baseline (train mean) | 0.970 | 0.685 | -0.001 | 52.0 |
| Ridge | 1.012 | 0.723 | -0.089 | 48.3 |
| XGBoost | 0.969 | 0.684 | 0.002 | 52.0 |
| Keras MLP | 1.028 | 0.743 | -0.123 | 48.7 |
| fastai | 1.053 | 0.770 | -0.179 | 50.8 |
| TabNet | 0.966 | 0.688 | 0.008 | 51.5 |
| PyTorch Lightning | 1.081 | 0.792 | -0.243 | 50.6 |

**Reading the results honestly**
- `same_day`: all frameworks reach R2 ~0.93-0.95 and ~92% directional accuracy, but even Ridge does, because
  the index is a weighted sum of its constituents. Differences between frameworks are within run-to-run noise.
- `next_day`: no model meaningfully beats the train-mean baseline (R2 ~ 0). Daily index returns are close
  to unpredictable from past prices; this is expected, not a bug.

## Explainability (LIME)
`lime_explain.py` explains individual test days (biggest up day, biggest down day, a typical day) and
aggregates |LIME weight| over 100 test days for a global ranking, compared with XGBoost's built-in importance.
In `same_day`, ICICI, HDFC, Axis, Kotak and breadth dominate in both methods. In `next_day` the weights are
tiny, showing the model has almost no signal. LIME is a local linear approximation: it describes what the
model uses, not what causes returns.

## Files
- `data_utils.py` - download, feature engineering (both modes), chronological split
- `eda.py` - EDA plots
- `train_models.py` - five frameworks + baseline/Ridge, metrics, plots
- `lime_explain.py` - LIME explanations
- `results/` - metric tables from the reported run
- `figures/` - generated plots (EDA, model predictions, feature importance, LIME)
