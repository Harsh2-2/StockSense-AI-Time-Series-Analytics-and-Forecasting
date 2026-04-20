# Data Analytics and Insights: Stock Forecasting with RNN, LSTM, and GRU

## Category Fit (Data Analytics and Insights)

This project fits the **Data Analytics and Insights** category because it turns raw market time-series data into decision-ready insights:
- **Decision Models:** Forecasts next-step stock closing price using sequence models.
- **Market Research:** Uses trend/momentum/volatility indicators to capture market behavior.
- **Risk Insight Signals:** Evaluates error and fit (RMSE, MAE, R2) to compare model reliability for decision support.

The output is not only a trained model, but also an interpretable analytics pipeline and measurable model performance.

## Problem Statement

Given historical stock market data, build an end-to-end analytics and machine learning pipeline that:
1. Collects and prepares the data.
2. Engineers informative technical features.
3. Trains deep learning time-series models (RNN, LSTM, GRU).
4. Predicts stock closing price.
5. Evaluates and compares model quality for business/analysis usage.

## What the Model Does

The model learns sequential patterns in stock data to predict the future closing price from recent historical windows.

Input features include:
- Price columns: `Close`, `Open`, `High`, `Low`, `Volume`
- Trend indicators: `SMA_20`, `EMA_20`
- Momentum indicators: `RSI_14`, `MACD`
- Volatility indicators: `BB_high`, `BB_low`
- Return signal: `Returns`

Target:
- Next closing price value (scaled during training, inverse-transformed for evaluation).

## Analytics + ML Pipeline

1. **Data ingestion** (`src/dataloader.py`)  
   Downloads historical stock data from Yahoo Finance using `yfinance`.

2. **Feature engineering** (`src/preprocessing.py`)  
   Adds technical indicators and return-based features.

3. **Preprocessing** (`src/preprocessing.py`)  
   Scales features with MinMaxScaler and creates rolling sequences for time-series learning.

4. **Modeling** (`src/models.py`)  
   Defines RNN, LSTM, and GRU architectures in PyTorch.

5. **Training** (`src/train_rnn.py`, `src/train_lstm.py`, `src/train_gru.py`)  
   Trains selected model and saves weights.

6. **Evaluation** (`src/evaluation.py`)  
   Computes RMSE, MAE, and R2 and optionally plots actual vs predicted prices.

7. **Entry point** (`src/main.py`)  
   CLI command to run full train + evaluate workflow.

## Project Structure

- `src/dataloader.py`: data download
- `src/preprocessing.py`: indicators, scaling, sequence creation
- `src/models.py`: RNN/LSTM/GRU classes
- `src/train_rnn.py`: RNN trainer
- `src/train_lstm.py`: LSTM trainer
- `src/train_gru.py`: GRU trainer
- `src/evaluation.py`: metrics and plot
- `src/main.py`: command-line runner
- `requirements.txt`: dependencies

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Train and evaluate one model at a time:

```bash
python -m src.main --model lstm --ticker AAPL --epochs 50
python -m src.main --model gru --ticker AAPL --epochs 50
python -m src.main --model rnn --ticker AAPL --epochs 50
```

Optional flags:
- `--seq-length 30`: sequence window size
- `--no-plot`: disable chart display

Quick smoke test:

```bash
python -m src.main --model lstm --ticker AAPL --epochs 1 --no-plot
```

## Outputs

1. **Saved model files** (project root):
   - `lstm_<TICKER>.pth`
   - `gru_<TICKER>.pth`
   - `RNN_<TICKER>.pth`

2. **Evaluation metrics**:
   - RMSE (lower is better)
   - MAE (lower is better)
   - R2 (higher is better)

3. **Visual analytics**:
   - Predicted vs actual price curve (if plotting enabled)

## Why This Is Submission-Ready

- Complete end-to-end pipeline from raw data to evaluated prediction.
- Multiple sequence models implemented for comparison.
- Clear CLI-based reproducible execution.
- Readable module structure and documented workflow.

## Notes

- Internet is required at runtime to download market data.
- Training time depends on epochs, ticker history length, and hardware.

