# market-pulse
# =========================
# INSTALLATION & IMPORTS
# =========================
!pip install yfinance ta -q

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD

# =========================
# SETTINGS
# =========================
TICKER = "TSLA"
START = "2015-01-01"
END = "2024-12-31"
SEQ_LENGTH = 60  # Look back 60 trading days (~3 months)

print(f"Initializing Leak-Free Framework for: {TICKER}")

# =========================
# DATA PREPARATION & ADVANCED FEATURES
# =========================
df = yf.download(TICKER, start=START, end=END)
df = df.copy()

# 1. Calculate base daily return
df['Return'] = df['Close'].pct_change()

# 2. Add Alpha Technical Indicators (Rich Feature Set)
df['RSI'] = RSIIndicator(df['Close'].squeeze(), window=14).rsi()
macd_init = MACD(df['Close'].squeeze())
df['MACD_diff'] = macd_init.macd_diff()
stoch = StochasticOscillator(df['High'].squeeze(), df['Low'].squeeze(), df['Close'].squeeze())
df['Stoch'] = stoch.stoch()

# 3. Target Variable: Will TOMORROW's close be higher than TODAY's close?
# We shift the binary direction backward by 1 so day t matches day t+1's movement.
df['Target'] = (df['Return'].shift(-1) > 0).astype(int)

# Drop rows with NaNs caused by indicators and the target shift
df = df.dropna()

features = ['Close', 'Volume', 'Return', 'RSI', 'MACD_diff', 'Stoch']

# =========================
# TEMPORAL SPLIT
# =========================
train_size = int(len(df) * 0.8)
train_df = df[:train_size].copy()
test_df = df[train_size:].copy()

# =========================
# SCALE FEATURES (ZERO LEAKAGE)
# =========================
scaler = MinMaxScaler(feature_range=(0, 1))
train_features_scaled = scaler.fit_transform(train_df[features])
test_features_scaled = scaler.transform(test_df[features])

train_targets = train_df['Target'].values
test_targets = test_df['Target'].values

# =========================
# GENERATE SEQUENCES
# =========================
def create_binary_sequences(features_scaled, targets, seq_length):
    X, y = [], []
    # Stop before running out of target space
    for i in range(seq_length, len(features_scaled)):
        X.append(features_scaled[i-seq_length:i])
        y.append(targets[i-1]) # Target is already properly aligned
    return np.array(X), np.array(y)

X_train, y_train = create_binary_sequences(train_features_scaled, train_targets, SEQ_LENGTH)
X_test, y_test = create_binary_sequences(test_features_scaled, test_targets, SEQ_LENGTH)

# =========================
# ROBUST CLASSIFICATION MODEL
# =========================
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(32, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid') # Outputs probability between 0 and 1
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAINING MECHANICS
# =========================
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)

history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=60,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# =========================
# NEXT-DAY TEST EVALUATION
# =========================
# Generate probabilities across our entire test spectrum
pred_probabilities = model.predict(X_test).flatten()
# Classify as Up (1) if probability > 50%
pred_classes = (pred_probabilities > 0.5).astype(int)

acc = accuracy_score(y_test, pred_classes)

print("\n" + "="*30)
print("     REAL-WORLD PERFORMANCE     ")
print("="*30)
print(f"Next-Day Directional Accuracy: {acc * 100:.2f}%")
print("\nClassification Matrix Metrics:")
print(classification_report(y_test, pred_classes, target_names=['Down/Flat', 'Up']))

# =========================
# PURE TOMORROW PREDICTION (LIVE OUT OF SAMPLE)
# =========================
# Grab the absolute final sequence from our data window to project into tomorrow morning
live_window = test_features_scaled[-SEQ_LENGTH:]
tomorrow_probability = model.predict(live_window.reshape(1, SEQ_LENGTH, len(features)), verbose=0)[0, 0]

print("\n" + "="*30)
print(f"   LIVE NEXT-DAY FORECAST FOR THE NEXT SESSION   ")
print("="*30)
print(f"Probability that {TICKER} will finish HIGHER tomorrow: {tomorrow_probability * 100:.2f}%")
print(f"Actionable Model Decision: {'BUY / LONG' if tomorrow_probability > 0.5 else 'SELL / SHORT or CASH'}")
print("="*30)

# =========================
# HONEST EQUITY CURVE VALIDATION PLOT
# =========================
# Let's see what happens if we actually traded this strategy versus buying and holding.
test_returns = test_df['Return'].values[SEQ_LENGTH:]

# If model says 1, we get tomorrow's return. If 0, we sit in cash (0% return).
strategy_returns = np.where(pred_classes == 1, test_returns, 0)

cum_bh = np.cumprod(1 + test_returns) - 1
cum_strategy = np.cumprod(1 + strategy_returns) - 1

plt.figure(figsize=(12, 5))
plt.plot(cum_bh, label="Passive Buy & Hold", color='gray', alpha=0.6)
plt.plot(cum_strategy, label="LSTM Directional Strategy", color='darkgreen', linewidth=2)
plt.title(f"{TICKER} Trading Strategy Performance (Unbiased Test Profile)")
plt.ylabel("Cumulative Returns (%)")
plt.xlabel("Test Days")
plt.legend()
plt.grid(True)
plt.show()
