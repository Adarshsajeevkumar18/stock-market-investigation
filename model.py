import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib

# ---------------------- Config ----------------------
LOOKBACK = 100
EPOCHS = 50
BATCH_SIZE = 32

# ---------------------- Load Preprocessed Data ----------------------
train_scaled = pd.read_csv('train_scaled_pca.csv', index_col='Date', parse_dates=True)
test_scaled = pd.read_csv('test_scaled_pca.csv', index_col='Date', parse_dates=True)

features = train_scaled.columns.tolist()
print(f"📌 Features used: {features}")

# ---------------------- Create Lookback Sequences ----------------------
def create_sequences(data, lookback=LOOKBACK):
    X, y = [], []
    values = data.values
    for i in range(lookback, len(values)):
        X.append(values[i-lookback:i])
        y.append(values[i, 0])  # First column = Close
    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_scaled, LOOKBACK)
X_test, y_test = create_sequences(test_scaled, LOOKBACK)

print(f"✅ X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"✅ X_test: {X_test.shape}, y_test: {y_test.shape}")

# ---------------------- Build LSTM Model ----------------------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(LOOKBACK, X_train.shape[2])),
    Dropout(0.3),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1)  # Predict Close
])

model.compile(optimizer='adam', loss='mean_squared_error')

# ---------------------- Custom Callback for Accuracy ----------------------
class AccuracyCallback(Callback):
    def on_epoch_end(self, epoch, logs=None):
        y_pred = self.model.predict(X_test, verbose=0)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"Epoch {epoch+1}: Test MAE={mae:.6f}, R²={r2:.6f}")

# ---------------------- Callbacks ----------------------
checkpoint = ModelCheckpoint('best_lstm_model.keras', save_best_only=True, monitor='val_loss', mode='min')
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
accuracy_cb = AccuracyCallback()

# ---------------------- Train ----------------------
history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint, early_stop, accuracy_cb],
    verbose=1
)

# ---------------------- Evaluate ----------------------
loss = model.evaluate(X_test, y_test)
print(f"📈 Final Test Loss (MSE): {loss:.6f}")

# ---------------------- Plot Training Progress ----------------------
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("LSTM Training Progress")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------- Save Model ----------------------
model.save('final_lstm_model.keras')
print("✅ Training complete. Models saved.")
