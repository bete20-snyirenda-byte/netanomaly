import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

# ===============================
# 1. Load and preprocess data
# ===============================
file_path = "C:/Users/j/Desktop/traffic_stats_combined1.xlsx"
df = pd.read_excel(file_path)

if "time" not in df.columns:
    raise ValueError("No 'time' column found in Excel file")

df['time'] = pd.to_datetime(df['time'], errors='coerce', dayfirst=True)
df = df.dropna(subset=['time'])
df['day'] = df['time'].dt.dayofweek + 1
df['hour'] = df['time'].dt.hour

print("Data loaded successfully")
print(f"Total records: {len(df)}")
print(df[['time', 'day', 'hour']].head())

# Select numeric columns
numeric_features = df.select_dtypes(include=[np.number])

# Feature selection
if len(numeric_features.columns) > 10:
    print(f"Reducing features from {len(numeric_features.columns)} to 8")
    numeric_features = numeric_features.iloc[:, :8]

numeric_features = pd.concat([numeric_features, df[['day', 'hour']]], axis=1)
numeric_features = numeric_features.replace([np.inf, -np.inf], np.nan)
numeric_features = numeric_features.fillna(method='ffill').fillna(method='bfill')

print(f"Using {len(numeric_features.columns)} features: {list(numeric_features.columns)}")

# ===============================
# 2. Scale data
# ===============================
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(numeric_features)

# ===============================
# 3. Create sequences
# ===============================
SEQ_LEN = 72

def create_sequences(data, seq_length=SEQ_LEN):
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i+seq_length])
    return np.array(sequences)

X = create_sequences(scaled_data, SEQ_LEN)
print(f"\nSequence shape: {X.shape}")
print(f"Total sequences: {len(X)}")

# ===============================
# CRITICAL FIX: Train/Test Split
# ===============================
# Train on first 70% (assumed to be mostly normal traffic)
# This prevents the model from learning anomalous patterns
train_size = int(0.7 * len(X))
X_train = X[:train_size]
X_test = X  # We'll test on ALL data to find anomalies anywhere

print(f"\nSplit: {train_size} training sequences, {len(X_test)} test sequences")

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# ===============================
# 4. Define LSTM Autoencoder
# ===============================
class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size=32):
        super(LSTMAutoencoder, self).__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, n_features, batch_first=True)
        self.hidden_size = hidden_size

    def forward(self, x):
        _, (hidden, cell) = self.encoder(x)
        seq_len = x.size(1)
        decoder_hidden = hidden[-1:, :, :]
        decoder_cell = cell[-1:, :, :]
        decoder_input = decoder_hidden.transpose(0, 1).repeat(1, seq_len, 1)
        reconstructed, _ = self.decoder(decoder_input, (decoder_hidden, decoder_cell))
        return reconstructed

n_features = X.shape[2]
model = LSTMAutoencoder(n_features, hidden_size=32)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# ===============================
# 5. Train model ONLY on training data
# ===============================
EPOCHS = 15
BATCH_SIZE = 8

train_dataset = torch.utils.data.DataLoader(X_train_tensor, batch_size=BATCH_SIZE, shuffle=True)

print(f"\nTraining on NORMAL data only (first 70%)...")
model.train()

for epoch in range(EPOCHS):
    epoch_loss = 0
    batch_count = 0
    
    for batch_idx, batch in enumerate(train_dataset):
        reconstructed = model(batch)
        loss = criterion(reconstructed, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        batch_count += 1
        
        if batch_idx % 10 == 0:
            del reconstructed
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    avg_loss = epoch_loss / batch_count
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.6f}")

# ===============================
# 6. Calculate threshold from training data
# ===============================
print("\nCalculating threshold from training data...")
model.eval()

train_mse = []
with torch.no_grad():
    for i in range(0, len(X_train_tensor), BATCH_SIZE):
        batch = X_train_tensor[i:i+BATCH_SIZE]
        reconstructed = model(batch)
        mse = torch.mean((batch - reconstructed) ** 2, dim=(1, 2))
        train_mse.append(mse.numpy())
        del reconstructed, batch

train_mse = np.concatenate(train_mse)

# Set threshold at 95th percentile of TRAINING errors
threshold = np.percentile(train_mse, 95)
print(f"Threshold (95th percentile of training errors): {threshold:.6f}")
print(f"Training error range: {train_mse.min():.6f} to {train_mse.max():.6f}")

# ===============================
# 7. Detect anomalies on ALL data
# ===============================
print("\nDetecting anomalies on full dataset...")

all_mse = []
with torch.no_grad():
    for i in range(0, len(X_test_tensor), BATCH_SIZE):
        batch = X_test_tensor[i:i+BATCH_SIZE]
        reconstructed = model(batch)
        mse = torch.mean((batch - reconstructed) ** 2, dim=(1, 2))
        all_mse.append(mse.numpy())
        del reconstructed, batch

reconstruction_errors = np.concatenate(all_mse)
anomalies = (reconstruction_errors > threshold).astype(int)

print(f"\nResults:")
print(f"Anomalies detected: {anomalies.sum()} out of {len(anomalies)} sequences")
print(f"Anomaly rate: {anomalies.sum() / len(anomalies) * 100:.2f}%")
print(f"Test error range: {reconstruction_errors.min():.6f} to {reconstruction_errors.max():.6f}")

# ===============================
# 8. Report anomaly times
# ===============================
time_info = df[['time', 'day', 'hour']].iloc[SEQ_LEN:].reset_index(drop=True)
anomalous_indices = np.where(anomalies == 1)[0]

# Create detailed anomaly report
anomaly_details = []
for idx in anomalous_indices:
    if idx < len(time_info):
        row = time_info.iloc[idx]
        anomaly_details.append({
            'time': row['time'],
            'day': row['day'],
            'hour': row['hour'],
            'reconstruction_error': reconstruction_errors[idx]
        })

anomaly_df = pd.DataFrame(anomaly_details)
anomaly_df = anomaly_df.sort_values('reconstruction_error', ascending=False)

print("\nTop 10 anomalies by reconstruction error:")
print(anomaly_df.head(10))

# Save to CSV
anomaly_df.to_csv("detected_anomalies.csv", index=False)
print(f"\nAll {len(anomaly_df)} anomalies saved to 'detected_anomalies.csv'")

# ===============================
# 9. Create visualizations
# ===============================
if "n_bytes" not in df.columns:
    print("\nWarning: No 'n_bytes' column found. Skipping plot.")
else:
    time_index = df['time'].iloc[SEQ_LEN:].reset_index(drop=True)
    n_bytes_values = df["n_bytes"].values[SEQ_LEN:]
    anomaly_points = anomalies == 1

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    # Plot 1: n_bytes with anomalies
    ax1.plot(time_index, n_bytes_values, label="n_bytes", color="blue", alpha=0.7, linewidth=1)
    ax1.scatter(time_index[anomaly_points], n_bytes_values[anomaly_points],
                color="red", marker="x", s=100, label=f"Anomalies ({anomalies.sum()})", zorder=5)
    ax1.set_title("Network Traffic with Detected Anomalies", fontsize=16, fontweight='bold')
    ax1.set_xlabel("Time", fontsize=12)
    ax1.set_ylabel("n_bytes", fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)

    # Plot 2: Reconstruction errors with threshold
    ax2.plot(time_index, reconstruction_errors, label="Reconstruction Error", 
             color="green", alpha=0.7, linewidth=1)
    ax2.axhline(y=threshold, color='red', linestyle='--', 
                label=f'Threshold (95th percentile: {threshold:.4f})', linewidth=2)
    ax2.scatter(time_index[anomaly_points], reconstruction_errors[anomaly_points],
                color="red", marker="o", s=50, label="Detected Anomalies", zorder=5, alpha=0.6)
    ax2.set_title("Reconstruction Error Over Time", fontsize=16, fontweight='bold')
    ax2.set_xlabel("Time", fontsize=12)
    ax2.set_ylabel("Mean Squared Error", fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    ax2.set_yscale('log')  # Log scale helps visualize the threshold better

    plt.tight_layout()
    plt.savefig("anomaly_detection_results.png", dpi=150, bbox_inches='tight')
    print("Visualization saved to 'anomaly_detection_results.png'")
    plt.show()

print("\n" + "="*50)
print("ANALYSIS COMPLETE!")
print("="*50)
print(f"Training: {train_size} sequences")
print(f"Testing: {len(X_test)} sequences")
print(f"Anomalies: {anomalies.sum()} ({anomalies.sum()/len(anomalies)*100:.2f}%)")
print(f"Threshold: {threshold:.6f}")
print("="*50)