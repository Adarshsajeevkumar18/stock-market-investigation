import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model
from datetime import timedelta
import tensorflow as tf
import random

# --- Set seed for reproducibility ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# --- Config ---
LOOKBACK = 100
VOLATILITY_YEARS = 3
RSI_SHOCK = 0.5
MACD_SHOCK = 0.2

# --- Load model & scalers ---
model = load_model('final_lstm_model_with_sentiment.keras')  # ✅ new model
scaler_close = joblib.load('scaler_close.pkl')
scaler_indicators = joblib.load('scaler_indicators.pkl')
pca = joblib.load('pca.pkl')

# --- Load full dataset with sentiment ---
df = pd.read_csv('final_stock_data_with_indicators_with_sentiment.csv', parse_dates=['Date'], index_col='Date')
features = ['Close', 'RSI', 'MACD', 'Volume', 'SentimentScore']  # ✅ include sentiment
df = df[features]

# --- Compute historical daily returns for volatility ---
returns = df['Close'].pct_change().dropna()
recent_returns = returns[returns.index >= (returns.index[-1] - pd.DateOffset(years=VOLATILITY_YEARS))]

# --- Indicator functions ---
def compute_RSI(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))

def compute_MACD(series, short=12, long=26):
    ema_short = series.ewm(span=short, adjust=False).mean()
    ema_long = series.ewm(span=long, adjust=False).mean()
    return ema_short - ema_long

# --- Seed with last 100 days till July 31 ---
seed_data = df.loc[:'2025-07-31'].tail(LOOKBACK).copy()
last_date = seed_data.index[-1]

# --- Forecast horizon: Aug 1 to Dec 31 ---
forecast_dates = pd.date_range('2025-08-01', '2025-12-31', freq='B')
FORECAST_DAYS = len(forecast_dates)

# --- Forecast Loop ---
future_data = seed_data.copy()
forecast_preds_scaled = []

for day in range(FORECAST_DAYS):
    # --- Build input with sentiment included ---
    indicators_scaled = scaler_indicators.transform(
        future_data[['RSI','MACD','Volume','SentimentScore']].tail(LOOKBACK)
    )
    pca_components = pca.transform(indicators_scaled)
    close_scaled = scaler_close.transform(future_data[['Close']].tail(LOOKBACK))
    last_seq = np.hstack([close_scaled, pca_components])[-LOOKBACK:]
    X_input = last_seq.reshape(1, LOOKBACK, last_seq.shape[1])

    # --- Predict next close ---
    next_close_scaled = model.predict(X_input, verbose=0)[0][0]
    next_close = scaler_close.inverse_transform([[next_close_scaled]])[0][0]

    # --- Apply volatility from historical distribution ---
    sampled_return = np.random.choice(recent_returns)
    next_close = future_data['Close'].iloc[-1] * (1 + sampled_return)

    # --- Generate next date ---
    next_date = last_date + timedelta(days=1)

    # --- Build new row with dynamic indicators & sentiment ---
    new_row = future_data.tail(1).copy()
    new_row.index = [next_date]
    new_row['Close'] = next_close

    temp_close = pd.concat([future_data['Close'], pd.Series(next_close, index=[next_date])])
    new_row['RSI'] = compute_RSI(temp_close).iloc[-1] + np.random.uniform(-RSI_SHOCK, RSI_SHOCK)
    new_row['MACD'] = compute_MACD(temp_close).iloc[-1] + np.random.uniform(-MACD_SHOCK, MACD_SHOCK)
    new_row['Volume'] = future_data['Volume'].mean()

    # ✅ For future sentiment, forward-fill last known SentimentScore
    new_row['SentimentScore'] = future_data['SentimentScore'].iloc[-1]

    # --- Append to dataset ---
    future_data = pd.concat([future_data, new_row])
    forecast_preds_scaled.append(next_close)
    last_date = next_date

# --- Prepare data for plotting ---
forecast_preds = np.array(forecast_preds_scaled)

# --- Plot ---
plt.figure(figsize=(12,6))
plt.plot(seed_data.index, seed_data['Close'], label='Actual Close (Until July 2025)', color='blue')
plt.plot(forecast_dates, forecast_preds, label='Predicted Close (Aug–Dec 2025)', color='orange')
plt.title("S&P 500: Aug–Dec 2025 Forecast (With Sentiment Score)")
plt.xlabel("Date")
plt.ylabel("Stock Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Save predictions ---
forecast_df = pd.DataFrame({'Date': forecast_dates, 'Predicted_Close': forecast_preds})
forecast_df.set_index('Date', inplace=True)
forecast_df.to_csv("forecast_aug_dec_2025_with_sentiment.csv")
print("✅ Saved extended forecast with sentiment to 'forecast_aug_dec_2025_with_sentiment.csv'")
