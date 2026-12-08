import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_FILE = "data/lstm_sequences.npz"
MODEL_FILE = "data/model_lstm.pt"
OUTPUT_FILE = "data/lstm_anomaly_results.csv"

BATCH_SIZE = 256

# ============================================================
# LSTM AUTOENCODER DEFINITION
# ============================================================

class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        latent_size,
        num_layers=1
    ):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.encoder_projection = nn.Linear(
            hidden_size,
            latent_size
        )

        self.decoder_projection = nn.Linear(
            latent_size,
            hidden_size
        )

        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_size,
            input_size
        )

    def forward(self, x):

        encoder_output, _ = self.encoder(x)

        last_hidden = encoder_output[:, -1, :]

        latent = self.encoder_projection(last_hidden)

        decoder_input = self.decoder_projection(latent)

        decoder_input = decoder_input.unsqueeze(1).repeat(
            1,
            x.size(1),
            1
        )

        decoder_output, _ = self.decoder(decoder_input)

        reconstructed = self.output_layer(
            decoder_output
        )

        return reconstructed


# ============================================================
# START
# ============================================================

print("=" * 60)
print("MODEL 2 — LSTM TEMPORAL ANOMALY SCORING")
print("=" * 60)

# ============================================================
# LOAD SEQUENCES
# ============================================================

print("\nLoading sequences...")

data = np.load(SEQUENCE_FILE)

X = data["X"].astype(np.float32)
users = data["users"]
end_dates = data["end_dates"]

print("Sequence shape:", X.shape)
print("Number of sequences:", len(X))

# ============================================================
# LOAD MODEL INFORMATION
# ============================================================

print("\nLoading trained LSTM Autoencoder...")

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu"
)

input_size = checkpoint["input_size"]
hidden_size = checkpoint["hidden_size"]
latent_size = checkpoint["latent_size"]
num_layers = checkpoint["num_layers"]

print("Input size:", input_size)
print("Hidden size:", hidden_size)
print("Latent size:", latent_size)
print("Number of layers:", num_layers)

# ============================================================
# CREATE MODEL
# ============================================================

model = LSTMAutoencoder(
    input_size=input_size,
    hidden_size=hidden_size,
    latent_size=latent_size,
    num_layers=num_layers
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nModel loaded successfully.")

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)

print("Scoring device:", device)

# ============================================================
# DATA LOADER
# ============================================================

tensor_X = torch.tensor(
    X,
    dtype=torch.float32
)

dataset = TensorDataset(tensor_X)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ============================================================
# CALCULATE RECONSTRUCTION ERROR
# ============================================================

print("\nCalculating reconstruction errors...")

scores = []

with torch.no_grad():

    for batch in loader:

        batch_X = batch[0].to(device)

        reconstructed = model(batch_X)

        # Mean squared reconstruction error
        batch_error = torch.mean(
            (batch_X - reconstructed) ** 2,
            dim=(1, 2)
        )

        scores.extend(
            batch_error.cpu().numpy()
        )

scores = np.array(scores)

print("Scores calculated:", len(scores))

# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results = pd.DataFrame({
    "user": users,
    "day": pd.to_datetime(end_dates),
    "lstm_reconstruction_error": scores
})

# ============================================================
# NORMALIZED TEMPORAL ANOMALY SCORE
# ============================================================

# Rank-based percentile score:
# 0 = relatively normal
# 1 = most unusual

results["lstm_anomaly_score"] = (
    results["lstm_reconstruction_error"]
    .rank(pct=True)
)

# ============================================================
# RANK
# ============================================================

results = results.sort_values(
    "lstm_anomaly_score",
    ascending=False
).reset_index(drop=True)

results["lstm_rank"] = (
    np.arange(len(results)) + 1
)

# ============================================================
# SAVE
# ============================================================

results.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("LSTM TEMPORAL SCORING COMPLETE")
print("=" * 60)

print("\nRows scored:", len(results))

print(
    "Minimum reconstruction error:",
    results["lstm_reconstruction_error"].min()
)

print(
    "Maximum reconstruction error:",
    results["lstm_reconstruction_error"].max()
)

print(
    "Mean reconstruction error:",
    results["lstm_reconstruction_error"].mean()
)

print("\nResults saved to:")
print(OUTPUT_FILE)

print("\nTop 10 temporal anomalies:")

print(
    results[
        [
            "user",
            "day",
            "lstm_reconstruction_error",
            "lstm_anomaly_score",
            "lstm_rank"
        ]
    ].head(10).to_string(index=False)
)