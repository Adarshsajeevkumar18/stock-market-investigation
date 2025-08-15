import yfinance as yf
import pandas as pd

# ---------------------- Config ----------------------
ticker = "^GSPC"  # S&P 500 Index
start_date = "1990-01-01"
end_date = "2025-07-31"

# ---------------------- Download Data ----------------------
df = yf.download(ticker, start=start_date, end=end_date)

# Rename 'Adj Close' to 'Close' to match your pipeline
df = df.rename(columns={'Adj Close': 'Close'})

# Keep only the needed columns
df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

# Save to CSV
df.to_csv("sp500_1990_2025.csv")

print("✅ Download complete!")
print(f"📈 Data range: {df.index.min().date()} to {df.index.max().date()}")
print(f"📁 Saved as sp500_1990_2025.csv")
