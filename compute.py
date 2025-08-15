import pandas as pd

# --- Load Data ---
df = pd.read_csv("sp500_1990_2025.csv", parse_dates=['Date'], index_col='Date')
df.sort_index(inplace=True)  # Ensure chronological order

# --- RSI Function ---
def compute_RSI(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / (avg_loss + 1e-9)  # Avoid division by zero
    rsi = 100 - (100 / (1 + rs))
    return rsi

# --- MACD Function ---
def compute_MACD(series, short=12, long=26, signal=9):
    ema_short = series.ewm(span=short, adjust=False).mean()
    ema_long = series.ewm(span=long, adjust=False).mean()
    macd_line = ema_short - ema_long
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line

# --- Compute RSI & MACD ---
df['RSI'] = compute_RSI(df['Close'])
df['MACD'], df['MACD_Signal'] = compute_MACD(df['Close'])

# --- Drop NaN values from initial periods ---
df.dropna(inplace=True)

# --- Save Output ---
df.to_csv("final_stock_data_with_indicators.csv")
print("✅ RSI & MACD calculated and saved to 'final_stock_data_with_indicators.csv'")
print(df[['Close', 'RSI', 'MACD', 'MACD_Signal']].head())
