import os
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless backend for server-side plotting
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from sklearn.preprocessing import MinMaxScaler

# =========================================================
# Flask app setup (serve frontend + APIs)
# =========================================================
app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Global storage
uploaded_df = None
trained_model = None
scaler = None
anomalies = None
SEQ_LEN = 144  # sequence length


# =========================================================
# Utility: LSTM Autoencoder
# =========================================================
class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size=64):
        super(LSTMAutoencoder, self).__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, n_features, batch_first=True)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        hidden = hidden.repeat(x.size(1), 1, 1).permute(1, 0, 2)
        reconstructed, _ = self.decoder(hidden)
        return reconstructed


def create_sequences(data, seq_length=SEQ_LEN):
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i+seq_length])
    return np.array(sequences)


# =========================================================
# Routes
# =========================================================

@app.route('/')
def index():
    """Serve the frontend index.html"""
    return app.send_static_file('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_file():
    global uploaded_df, trained_model, scaler, anomalies

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    try:
        df = pd.read_excel(file)

        if "time" not in df.columns:
            return jsonify({"error": "No 'time' column found"}), 400
        if "n_bytes" not in df.columns:
            return jsonify({"error": "No 'n_bytes' column found"}), 400

        # Preprocess
        df['time'] = pd.to_datetime(df['time'], errors='coerce', dayfirst=True)
        df = df.dropna(subset=['time'])
        df['day'] = df['time'].dt.dayofweek + 1
        df['hour'] = df['time'].dt.hour

        numeric_features = df.select_dtypes(include=[np.number])
        numeric_features = pd.concat([numeric_features, df[['day', 'hour']]], axis=1)
        numeric_features = numeric_features.replace([np.inf, -np.inf], np.nan)
        numeric_features = numeric_features.fillna(method='ffill').fillna(method='bfill')

        # Scale
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(numeric_features)

        # Sequences
        X = create_sequences(scaled_data, SEQ_LEN)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        # Model
        n_features = X.shape[2]
        model = LSTMAutoencoder(n_features)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Train (short for dev)
        EPOCHS = 2
        BATCH_SIZE = 16
        dataset = torch.utils.data.DataLoader(X_tensor, batch_size=BATCH_SIZE, shuffle=True)

        for epoch in range(EPOCHS):
            for batch in dataset:
                reconstructed = model(batch)
                loss = criterion(reconstructed, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Detect anomalies
        model.eval()
        with torch.no_grad():
            reconstructed = model(X_tensor)
            mse = torch.mean((X_tensor - reconstructed) ** 2, dim=(1, 2))

        threshold = np.percentile(mse.numpy(), 99)
        anomalies = (mse.numpy() > threshold).astype(int)

        # Save globals
        uploaded_df = df
        trained_model = model

        return jsonify({
            "message": "File processed and model trained",
            "anomalies_detected": int(anomalies.sum())
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def stats():
    if uploaded_df is None:
        return jsonify({"error": "No dataset uploaded"}), 400

    return jsonify({
        "rows": len(uploaded_df),
        "columns": list(uploaded_df.columns),
        "start_time": str(uploaded_df['time'].min()),
        "end_time": str(uploaded_df['time'].max())
    })


@app.route('/api/plot', methods=['GET'])
def plot():
    if uploaded_df is None or anomalies is None:
        return jsonify({"error": "No data available"}), 400

    time_index = uploaded_df['time'].iloc[SEQ_LEN:]
    n_bytes_values = uploaded_df["n_bytes"].values[SEQ_LEN:]
    anomaly_points = anomalies == 1

    plt.figure(figsize=(12, 5))
    plt.plot(time_index, n_bytes_values, label="n_bytes", color="blue")
    plt.scatter(time_index[anomaly_points],
                n_bytes_values[anomaly_points],
                color="red", marker="x", label="Anomalies")
    plt.legend()
    plt.title("Anomalies in n_bytes Over Time")

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()
    return send_file(buf, mimetype='image/png')


@app.route('/api/anomalies', methods=['GET'])
def anomaly_times():
    if uploaded_df is None or anomalies is None:
        return jsonify({"error": "No anomalies available"}), 400

    time_info = uploaded_df[['time', 'day', 'hour']].iloc[SEQ_LEN:]
    anomalous_times = time_info[anomalies == 1]
    return jsonify(anomalous_times.to_dict(orient="records"))


# =========================================================
# Run server
# =========================================================
if __name__ == '__main__':
    app.run(debug=True, port=5000)
