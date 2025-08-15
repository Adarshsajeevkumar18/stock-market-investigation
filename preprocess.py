import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import joblib

# ---------------------- Helper: Compute RSI ----------------------
def compute_RSI(series, period=14):
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    avg_gain = pd.Series(gain, index=series.index).rolling(window=period, min_periods=period).mean()
    avg_loss = pd.Series(loss, index=series.index).rolling(window=period, min_periods=period).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi

# ---------------------- Helper: Compute MACD ----------------------
def compute_MACD(series, short_window=12, long_window=26, signal_window=9):
    ema_short = series.ewm(span=short_window, adjust=False).mean()
    ema_long = series.ewm(span=long_window, adjust=False).mean()
    macd_line = ema_short - ema_long
    signal_line = macd_line.ewm(span=signal_window, adjust=False).mean()
    return macd_line, signal_line

# ---------------------- Load Raw Data ----------------------
df = pd.read_csv('sp500_1990_2025.csv', parse_dates=['Date'], index_col='Date')

# ---------------------- Split by Date ----------------------
train_df = df.loc[:'2024-12-31'].copy()

# Warm-up: last 30 days of 2024 + 2025 test range
warmup = df.loc['2024-12-01':'2024-12-31'].copy()
test_df = pd.concat([warmup, df.loc['2025-01-01':'2025-07-31']]).copy()

print(f"Training range: {train_df.index.min().date()} to {train_df.index.max().date()}")
print(f"Testing range: {test_df.index.min().date()} to {test_df.index.max().date()} (includes warm-up)")

# ---------------------- Compute Indicators Separately ----------------------
# Training indicators
train_df['RSI'] = compute_RSI(train_df['Close'])
macd_line, _ = compute_MACD(train_df['Close'])
train_df['MACD'] = macd_line

# Test indicators (computed on warm-up + test)
test_df['RSI'] = compute_RSI(test_df['Close'])
macd_line, _ = compute_MACD(test_df['Close'])
test_df['MACD'] = macd_line

# Remove warm-up rows (keep only Jan–Jul 2025 for testing)
test_df = test_df.loc['2025-01-01':]

# Drop NaNs created by indicator windows
train_df = train_df.dropna()
test_df = test_df.dropna()

# ---------------------- Select Features ----------------------
features = ['Close', 'RSI', 'MACD', 'Volume']
train_df = train_df[features]
test_df = test_df[features]

# ---------------------- Scale Close ----------------------
scaler_close = MinMaxScaler()
train_close_scaled = scaler_close.fit_transform(train_df[['Close']])
test_close_scaled = scaler_close.transform(test_df[['Close']])

# ---------------------- Scale Indicators ----------------------
scaler_indicators = MinMaxScaler()
train_indicators_scaled = scaler_indicators.fit_transform(train_df[['RSI', 'MACD', 'Volume']])
test_indicators_scaled = scaler_indicators.transform(test_df[['RSI', 'MACD', 'Volume']])

# ---------------------- Apply PCA ----------------------
pca = PCA(n_components=0.95)
train_pca = pca.fit_transform(train_indicators_scaled)
test_pca = pca.transform(test_indicators_scaled)

# ---------------------- Combine Close + PCA ----------------------
train_scaled = np.hstack([train_close_scaled, train_pca])
test_scaled = np.hstack([test_close_scaled, test_pca])

pca_columns = [f'PCA{i+1}' for i in range(pca.n_components_)]
scaled_columns = ['Close'] + pca_columns

train_scaled_df = pd.DataFrame(train_scaled, index=train_df.index, columns=scaled_columns)
test_scaled_df = pd.DataFrame(test_scaled, index=test_df.index, columns=scaled_columns)

# ---------------------- Save ----------------------
train_scaled_df.to_csv('train_scaled_pca.csv')
test_scaled_df.to_csv('test_scaled_pca.csv')
joblib.dump(scaler_close, 'scaler_close.pkl')
joblib.dump(scaler_indicators, 'scaler_indicators.pkl')
joblib.dump(pca, 'pca.pkl')

print(f"✅ Preprocessing complete.")
print(f"Training samples: {train_scaled_df.shape}, Test samples: {test_scaled_df.shape}")
print(f"PCA Components: {pca.n_components_}")
