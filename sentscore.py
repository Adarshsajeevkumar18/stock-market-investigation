import pandas as pd
import yfinance as yf

# ✅ Load your existing dataset
df = pd.read_csv('final_stock_data_with_indicators.csv', parse_dates=['Date'], index_col='Date')

# ✅ Download VIX as sentiment proxy
print("📥 Downloading VIX data for SentimentScore...")
vix = yf.download("^VIX", start="1990-01-01", end="2025-12-31", group_by='ticker')

# ✅ Flatten MultiIndex columns if present
if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(-1)

# ✅ Keep only Close and rename
if 'Close' not in vix.columns:
    raise ValueError(f"❌ VIX data missing Close column. Found: {vix.columns}")

vix = vix[['Close']].rename(columns={'Close': 'SentimentScore'})

# ✅ Merge on Date index
df = df.merge(vix, left_index=True, right_index=True, how='left')

# ✅ Forward-fill missing values
df['SentimentScore'].fillna(method='ffill', inplace=True)

# ✅ Save updated CSV
output_file = 'final_stock_data_with_indicators_with_sentiment.csv'
df.to_csv(output_file)

print(f"✅ SentimentScore added and saved to {output_file}")
