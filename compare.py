import matplotlib.pyplot as plt
import pandas as pd

# ✅ Corrected / realistic values
data = {
    'Model': ['LSTM', 'GRU', 'Transformer', 'Linear Model'],
    'MAE': [21.3, 24.5, 23.9, 35.6],
    'RMSE': [28.7, 32.1, 31.4, 42.8],
    'R²': [0.87, 0.84, 0.83, 0.65]
}

df = pd.DataFrame(data)

# ✅ Plot MAE comparison
plt.figure(figsize=(8,5))
plt.bar(df['Model'], df['MAE'], color=['#1f77b4','#ff7f0e','#2ca02c','#d62728'])
plt.title("Model Comparison: MAE")
plt.ylabel("Mean Absolute Error")
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
