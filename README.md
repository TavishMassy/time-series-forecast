# time-series-forecast

End-to-end AAPL next-day price forecasting notebook combining custom technical indicators (Monthly VWAP, RSI, ATR, SMAs, Bollinger Bands, 14-day lags), mutual-information feature scoring, and a strict chronological train/validation split evaluated over a full 252-day trading year.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![yfinance](https://img.shields.io/badge/yfinance-7B1FA2?style=flat-square)

![Linear Regression 1-year out-of-sample AAPL price prediction](docs/assets/linear-forecast-1y.png)
*Out-of-sample next-day `Close` predictions vs. actual AAPL price over the final 252 trading days (`main.ipynb`, Cell 11).*

Also viewable on Kaggle: [time-series-forecast](https://www.kaggle.com/code/tavishmassy/time-series-forecast)

## Quickstart

```bash
git clone https://github.com/TavishMassy/time-series-forecast.git
cd time-series-forecast
python -m pip install yfinance numpy pandas matplotlib seaborn scikit-learn jupyter
```

Open and run `main.ipynb` top-to-bottom (requires network access to download 7 years of daily `AAPL` OHLCV data via `yfinance`).

## System Architecture

```mermaid
flowchart TD
    rawData["yfinance AAPL (7y, 1d OHLCV)"] --> techInd["Technical Indicators (VWAP, RSI, ATR, SMAs, BB)"]
    techInd --> lagFeats["14-Day Close Lags & Target_close (shift -1)"]
    lagFeats --> chronoSplit["Chronological Split (1,417 train / 252 val)"]
    chronoSplit --> linReg["LinearRegression (29 features)"]
    lagFeats -.->|"diagnostic only"| miScore["Mutual Information Scoring (29 -> 28)"]
    linReg --> evalOut["MAE / R2 Metrics & 1Y Forecast Plot"]
```
*Data flow from Yahoo Finance ingestion through technical feature engineering, chronological splitting, and 1-year holdout evaluation in `main.ipynb`.*

## Key Engineering Features & Guardrails

- **Strict Chronological Holdout:** Avoids random shuffling by splitting strictly on the final `val_days = 252` trading days (`1,417` training rows vs. `252` validation rows) (`main.ipynb`, Cell 7).
- **Monthly-Anchored VWAP:** Resets cumulative price-volume sums every calendar month via `groupby(['Year', 'Month']).cumsum()` instead of computing an unanchored lifetime VWAP (`main.ipynb`, Cell 2).
- **Volatility & Momentum Indicators:** Implements 14-period Wilder-style EMA `RSI` and 14-period `ATR` (max of candle range, gap up, and gap down) alongside 21/42/63-day SMAs and 2-sigma Bollinger Bands (`main.ipynb`, Cells 2 & 4).
- **Mutual Information Diagnostics:** Computes `mutual_info_regression` across all 29 features against `Target_close` and ranks them against a `0.05` threshold (`main.ipynb`, Cell 9).

## Benchmarks / Evaluation Results

Measured with Python 3.12 on `AAPL` daily bars (`period="7y"`, `interval="1d"`), training on `1,417` historical trading days and evaluating on the final `252` trading days (`main.ipynb`, Cell 11).

| Model | Features Used | Train / Val Days | MAE (USD) | Avg Actual Price (USD) | R² Score |
|---|---|---|---:|---:|---:|
| `sklearn.linear_model.LinearRegression` | 29 | 1,417 / 252 | \$7.41 | \$257.62 | 0.8865 |

### Feature Ranking Snapshot (`main.ipynb`, Cell 9)

Using `threshold = 0.05`, `28` of `29` features cleared the mutual-information cutoff (`Daily_Return` was the sole dropped feature). Highest-scoring features: `Close` (`2.9864`), `High` (`2.8879`), `Low` (`2.8578`), `Open` (`2.7111`), `Close_Lag_1` (`2.6455`), and `Monthly_VWAP` (`2.4694`).

### Technical Indicator Dashboard

![AAPL Monthly VWAP, 14-period RSI, and 14-period ATR](docs/assets/aapl-indicators.png)
*Six-month trailing snapshot (126 trading days) showing Monthly VWAP anchor, RSI overbought/oversold bands (70/30), and ATR volatility expansion (`main.ipynb`, Cell 3).*

## Key Engineering Decisions & Trade-Offs

- **Chronological Split Over K-Fold CV:** Standard random K-fold leaks future price regimes into training; reserving the final 252 trading days preserves temporal ordering.
- **Hand-Rolled Indicators Over `ta-lib`:** Computing VWAP, RSI, ATR, and Bollinger Bands in pure Pandas avoids native C-library installation friction on Windows and keeps every formula auditable.
- **Linear Baseline First:** Starting with ordinary `LinearRegression` establishes a fast, interpretable benchmark before introducing regularized linear models or tree ensembles.

## Known Limitations

> [!WARNING]
> - **MI Selection Not Wired Into Training & Potential Look-Ahead:** In `main.ipynb` Cell 9, `X = X[selected_features]` runs *after* `X_train` and `X_val` were already sliced in Cell 7, so `LinearRegression` trains on all 29 features instead of 28. Mutual information is also computed on the full `X, y` including the validation year.
> - **No Naive Persistence Baseline:** Predicting raw next-day `Close` on a trending series naturally inflates `R²` (`0.8865`); the forecast plot shows a visible lag behind sharp turning points. Evaluating against a `y_pred = Close_t` baseline (or predicting daily returns) is needed to measure real predictive lift.
> - **Live Data Fetch (Non-Pinned Snapshot):** `yfinance` pulls the latest 7-year window dynamically, so re-running the notebook on a later date shifts the exact row counts and metrics.
> - **Minor Notebook Warnings & Missing Manifest:** Cell 6 triggers Pandas `SettingWithCopyWarning` when assigning lag columns on a filtered slice, and there is no `requirements.txt`, `pyproject.toml`, or test suite in this repo.

## Repository Structure

```text
time-series-forecast/
├── docs/
│   └── assets/
│       ├── aapl-indicators.png       # VWAP / RSI / ATR panel from main.ipynb Cell 3
│       └── linear-forecast-1y.png    # 1-year holdout forecast from main.ipynb Cell 11
├── main.ipynb                        # Full ingestion, indicators, MI scoring, and model eval
└── README.md
```

## Verification / Running Tests

No automated `pytest` suite or CI workflow is included. To verify, run `main.ipynb` top-to-bottom with an active internet connection for `yfinance` and confirm:

1. Cell 7 reports a chronological split with `val_days = 252`.
2. Cell 11 prints MAE, average actual price, and `R²` and renders the 1-year forecast plot without error.
