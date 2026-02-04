# ============================================================
# Regime-Aware, Multi-Horizon, Uncertainty-Aware LSTM
# Enhanced Version for Journal Publication (IJF)
# ============================================================

# -----------------------------
# 0. Environment & Imports
# -----------------------------
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU for reproducibility

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             mean_absolute_percentage_error, r2_score)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from hmmlearn.hmm import GaussianHMM
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Create results directory
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Set publication-quality plot style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

# -----------------------------
# 1. Load & Clean Data
# -----------------------------
DATA_PATH = "data/alphabet.csv"
df = pd.read_csv(DATA_PATH)
df.rename(columns={'Close/Last': 'Close'}, inplace=True)
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)
df.set_index('Date', inplace=True)
df['Close'] = df['Close'].replace(r'[\$,]', '', regex=True).astype(float)

print("=" * 60)
print("DATA STATISTICS")
print("=" * 60)
print(f"Date Range: {df.index.min()} to {df.index.max()}")
print(f"Total Trading Days: {len(df)}")
print(f"Price Range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
print()

# -----------------------------
# 2. Feature Engineering
# -----------------------------
df['Return'] = df['Close'].pct_change()
df['Volatility'] = df['Return'].rolling(10).std()
df['Momentum'] = df['Close'] - df['Close'].shift(10)
df['MA_5'] = df['Close'].rolling(5).mean()
df['MA_20'] = df['Close'].rolling(20).mean()
df['Volume_Change'] = df['Volume'].pct_change()
df.dropna(inplace=True)

# -----------------------------
# 3. Market Regime Detection
# -----------------------------
returns = df[['Return']].values
hmm = GaussianHMM(
    n_components=3,  # Bull / Bear / Sideways
    covariance_type="diag",
    n_iter=1000,
    random_state=42
)
hmm.fit(returns)
df['Regime'] = hmm.predict(returns)

# Identify regime characteristics
regime_stats = df.groupby('Regime')['Return'].agg(['mean', 'std', 'count'])
regime_stats = regime_stats.sort_values('mean')
regime_mapping = {regime_stats.index[0]: 'Bear', 
                  regime_stats.index[1]: 'Sideways',
                  regime_stats.index[2]: 'Bull'}
df['Regime_Label'] = df['Regime'].map(regime_mapping)

print("=" * 60)
print("MARKET REGIME ANALYSIS")
print("=" * 60)
print(regime_stats)
print()

# -----------------------------
# 4. Feature Scaling
# -----------------------------
FEATURES = ['Close', 'Return', 'Volatility', 'Momentum', 'Regime', 'MA_5', 'MA_20']
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[FEATURES])

# -----------------------------
# 5. Sequence Creation
# -----------------------------
SEQ_LEN = 60
HORIZONS = [1, 7, 30]  # Multi-horizon forecasting

def create_sequences(data, seq_len, horizons):
    X, y = [], []
    max_h = max(horizons)
    for i in range(len(data) - seq_len - max_h):
        X.append(data[i:i + seq_len])
        y.append([data[i + seq_len + h - 1, 0] for h in horizons])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, SEQ_LEN, HORIZONS)

# -----------------------------
# 6. Train / Validation / Test Split
# -----------------------------
train_idx = int(0.7 * len(X))
val_idx = int(0.85 * len(X))

X_train, y_train = X[:train_idx], y[:train_idx]
X_val, y_val = X[train_idx:val_idx], y[train_idx:val_idx]
X_test, y_test = X[val_idx:], y[val_idx:]

print("=" * 60)
print("DATA SPLIT")
print("=" * 60)
print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")
print()

# -----------------------------
# 7. Regime-Aware LSTM Model
# -----------------------------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQ_LEN, X.shape[2])),
    Dropout(0.3),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(32),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(len(HORIZONS))  # 1D, 7D, 30D outputs
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

print("=" * 60)
print("MODEL TRAINING")
print("=" * 60)
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

# -----------------------------
# 8. Monte Carlo Dropout Prediction
# -----------------------------
def mc_dropout_prediction(model, X, n_samples=100):
    preds = []
    for _ in range(n_samples):
        preds.append(model(X, training=True).numpy())
    preds = np.array(preds)
    return preds.mean(axis=0), preds.std(axis=0)

print("\n" + "=" * 60)
print("GENERATING PREDICTIONS WITH UNCERTAINTY QUANTIFICATION")
print("=" * 60)
mean_pred, std_pred = mc_dropout_prediction(model, X_test, n_samples=100)

# -----------------------------
# 9. Inverse Scaling
# -----------------------------
def inverse_close(pred):
    dummy = np.zeros((pred.shape[0], scaled_data.shape[1]))
    dummy[:, 0] = pred
    return scaler.inverse_transform(dummy)[:, 0]

pred_1d = inverse_close(mean_pred[:, 0])
pred_7d = inverse_close(mean_pred[:, 1])
pred_30d = inverse_close(mean_pred[:, 2])
std_1d = inverse_close(std_pred[:, 0]) - inverse_close(np.zeros_like(std_pred[:, 0]))
std_7d = inverse_close(std_pred[:, 1]) - inverse_close(np.zeros_like(std_pred[:, 1]))
std_30d = inverse_close(std_pred[:, 2]) - inverse_close(np.zeros_like(std_pred[:, 2]))

true_1d = inverse_close(y_test[:, 0])
true_7d = inverse_close(y_test[:, 1])
true_30d = inverse_close(y_test[:, 2])

# -----------------------------
# 10. Comprehensive Evaluation Metrics
# -----------------------------
def calculate_metrics(true, pred):
    """Calculate comprehensive performance metrics"""
    metrics = {
        'RMSE': np.sqrt(mean_squared_error(true, pred)),
        'MAE': mean_absolute_error(true, pred),
        'MAPE': mean_absolute_percentage_error(true, pred) * 100,
        'R2': r2_score(true, pred),
        'Max_Error': np.max(np.abs(true - pred)),
        'Mean_Error': np.mean(pred - true),
        'Std_Error': np.std(pred - true)
    }
    
    # Directional Accuracy
    true_direction = np.sign(np.diff(true))
    pred_direction = np.sign(np.diff(pred))
    metrics['Directional_Accuracy'] = np.mean(true_direction == pred_direction) * 100
    
    return metrics

results_df = pd.DataFrame()
for horizon, true, pred in [(1, true_1d, pred_1d), 
                             (7, true_7d, pred_7d), 
                             (30, true_30d, pred_30d)]:
    metrics = calculate_metrics(true, pred)
    metrics['Horizon'] = f"{horizon}-Day"
    results_df = pd.concat([results_df, pd.DataFrame([metrics])], ignore_index=True)

results_df = results_df[['Horizon', 'RMSE', 'MAE', 'MAPE', 'R2', 
                         'Directional_Accuracy', 'Max_Error', 'Mean_Error', 'Std_Error']]

print("\n" + "=" * 60)
print("COMPREHENSIVE EVALUATION RESULTS")
print("=" * 60)
print(results_df.to_string(index=False))
print()

# Save results to CSV
results_df.to_csv(f"{RESULTS_DIR}/performance_metrics.csv", index=False)

# -----------------------------
# 11. VISUALIZATION FUNCTIONS
# -----------------------------

def save_training_history(history):
    """Plot and save training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('Model Training History - Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Mean Absolute Error', fontsize=12)
    axes[1].set_title('Model Training History - MAE', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/training_history.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: training_history.png")

def save_forecast_comparison(true, pred, std, horizon):
    """Plot forecast vs actual with uncertainty bands"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = range(len(true))
    ax.plot(x, true, label='Actual Price', linewidth=2, color='#2E86AB', alpha=0.8)
    ax.plot(x, pred, label='Predicted Price', linewidth=2, color='#A23B72', linestyle='--')
    
    # Uncertainty bands
    upper = pred + 1.96 * std  # 95% confidence interval
    lower = pred - 1.96 * std
    ax.fill_between(x, lower, upper, alpha=0.25, label='95% Confidence Interval', color='#F18F01')
    
    ax.set_xlabel('Time Steps', fontsize=12)
    ax.set_ylabel('Stock Price ($)', fontsize=12)
    ax.set_title(f'{horizon}-Day Ahead Forecast with Uncertainty Quantification', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/forecast_{horizon}d.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: forecast_{horizon}d.png")

def save_error_distribution(true, pred, horizon):
    """Plot prediction error distribution"""
    errors = pred - true
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='#6A4C93')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[0].set_xlabel('Prediction Error ($)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title(f'{horizon}-Day Forecast Error Distribution', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot
    stats.probplot(errors, dist="norm", plot=axes[1])
    axes[1].set_title(f'{horizon}-Day Forecast Q-Q Plot', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/error_distribution_{horizon}d.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: error_distribution_{horizon}d.png")

def save_scatter_plot(true, pred, horizon):
    """Plot predicted vs actual scatter plot"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.scatter(true, pred, alpha=0.5, s=30, color='#1982C4')
    
    # Perfect prediction line
    min_val, max_val = min(true.min(), pred.min()), max(true.max(), pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    # R² annotation
    r2 = r2_score(true, pred)
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('Actual Price ($)', fontsize=12)
    ax.set_ylabel('Predicted Price ($)', fontsize=12)
    ax.set_title(f'{horizon}-Day Forecast: Predicted vs Actual', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/scatter_plot_{horizon}d.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: scatter_plot_{horizon}d.png")

def save_residual_plot(true, pred, horizon):
    """Plot residuals over time"""
    residuals = pred - true
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.scatter(range(len(residuals)), residuals, alpha=0.5, s=30, color='#8338EC')
    ax.axhline(0, color='red', linestyle='--', linewidth=2)
    ax.axhline(np.mean(residuals), color='green', linestyle='--', linewidth=2, 
               label=f'Mean Residual = {np.mean(residuals):.2f}')
    
    ax.set_xlabel('Time Steps', fontsize=12)
    ax.set_ylabel('Residuals ($)', fontsize=12)
    ax.set_title(f'{horizon}-Day Forecast Residual Plot', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/residual_plot_{horizon}d.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: residual_plot_{horizon}d.png")

def save_metrics_comparison():
    """Bar plot comparing metrics across horizons"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics_to_plot = ['RMSE', 'MAE', 'MAPE', 'Directional_Accuracy']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        bars = ax.bar(results_df['Horizon'], results_df[metric], color=colors[idx], alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'{metric} Across Forecast Horizons', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/metrics_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: metrics_comparison.png")

def save_regime_analysis():
    """Visualize market regimes"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Price with regime coloring
    regime_colors = {'Bull': '#27AE60', 'Bear': '#E74C3C', 'Sideways': '#F39C12'}
    for regime in df['Regime_Label'].unique():
        regime_data = df[df['Regime_Label'] == regime]
        axes[0].scatter(regime_data.index, regime_data['Close'], 
                       label=regime, alpha=0.6, s=10, color=regime_colors[regime])
    
    axes[0].set_ylabel('Close Price ($)', fontsize=12)
    axes[0].set_title('Stock Price with Market Regime Classification', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Regime distribution
    regime_counts = df['Regime_Label'].value_counts()
    axes[1].bar(regime_counts.index, regime_counts.values, 
                color=[regime_colors[r] for r in regime_counts.index], alpha=0.8, edgecolor='black')
    axes[1].set_ylabel('Number of Days', fontsize=12)
    axes[1].set_title('Market Regime Distribution', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/regime_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: regime_analysis.png")

def save_uncertainty_analysis():
    """Analyze prediction uncertainty across horizons"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    horizons_list = ['1-Day', '7-Day', '30-Day']
    avg_uncertainties = [np.mean(std_1d), np.mean(std_7d), np.mean(std_30d)]
    
    bars = ax.bar(horizons_list, avg_uncertainties, color='#E63946', alpha=0.8, edgecolor='black')
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'${height:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Average Uncertainty ($)', fontsize=12)
    ax.set_title('Prediction Uncertainty Across Forecast Horizons', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/uncertainty_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: uncertainty_analysis.png")

# -----------------------------
# 12. Generate All Visualizations
# -----------------------------
print("\n" + "=" * 60)
print("GENERATING PUBLICATION-QUALITY VISUALIZATIONS")
print("=" * 60)

save_training_history(history)
save_regime_analysis()
save_metrics_comparison()
save_uncertainty_analysis()

for horizon, true, pred, std in [(1, true_1d, pred_1d, std_1d),
                                  (7, true_7d, pred_7d, std_7d),
                                  (30, true_30d, pred_30d, std_30d)]:
    save_forecast_comparison(true, pred, std, horizon)
    save_error_distribution(true, pred, horizon)
    save_scatter_plot(true, pred, horizon)
    save_residual_plot(true, pred, horizon)

print("\n" + "=" * 60)
print("ALL VISUALIZATIONS SAVED SUCCESSFULLY")
print(f"Results saved in: {RESULTS_DIR}/")
print("=" * 60)