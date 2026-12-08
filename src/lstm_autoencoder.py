import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/lstm_sequences.npz"
MODEL_FILE = "data/model_lstm.pt"

BATCH_SIZE = 256
EPOCHS = 10
LEARNING_RATE = 0.001

HIDDEN_SIZE = 64
LATENT_SIZE = 32
NUM_LAYERS = 1

RANDOM_SEED = 42

# ============================================================
# SET RANDOM SEEDS
# ============================================================

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

print("=" * 60)
print("MODEL 2 — LSTM AUTOENCODER")
print("=" * 60)

# ============================================================
# LOAD SEQUENCES
# ============================================================

print("\nLoading LSTM sequences...")

data = np.load(INPUT_FILE)

X = data["X"]

print("Input sequence shape:", X.shape)

# Convert to float32 for PyTorch
X = X.astype(np.float32)

# ============================================================
# CREATE DATASET
# ============================================================

tensor_X = torch.tensor(X, dtype=torch.float32)

dataset = TensorDataset(tensor_X)

# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

train_size = int(0.8 * len(dataset))
validation_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(RANDOM_SEED)

train_dataset, validation_dataset = random_split(
    dataset,
    [train_size, validation_size],
    generator=generator
)

print("\nTraining sequences:", len(train_dataset))
print("Validation sequences:", len(validation_dataset))

# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ============================================================
# LSTM AUTOENCODER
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

        # Encoder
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

        # Decoder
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

        # ----------------------------------------------------
        # Encoder
        # ----------------------------------------------------

        encoder_output, (hidden, cell) = self.encoder(x)

        # Last timestep representation
        last_hidden = encoder_output[:, -1, :]

        # Compress into latent representation
        latent = self.encoder_projection(last_hidden)

        # ----------------------------------------------------
        # Decoder
        # ----------------------------------------------------

        decoder_input = self.decoder_projection(latent)

        # Repeat latent representation for every timestep
        decoder_input = decoder_input.unsqueeze(1).repeat(
            1,
            x.size(1),
            1
        )

        decoder_output, _ = self.decoder(decoder_input)

        # Reconstruct original features
        reconstructed = self.output_layer(
            decoder_output
        )

        return reconstructed


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nTraining device:", device)

# ============================================================
# CREATE MODEL
# ============================================================

input_size = X.shape[2]

model = LSTMAutoencoder(
    input_size=input_size,
    hidden_size=HIDDEN_SIZE,
    latent_size=LATENT_SIZE,
    num_layers=NUM_LAYERS
)

model = model.to(device)

print("\nModel architecture:")
print(model)

# ============================================================
# LOSS AND OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    for batch in train_loader:

        batch_X = batch[0].to(device)

        optimizer.zero_grad()

        reconstructed = model(batch_X)

        loss = criterion(
            reconstructed,
            batch_X
        )

        loss.backward()

        optimizer.step()

        total_train_loss += (
            loss.item() * batch_X.size(0)
        )

    average_train_loss = (
        total_train_loss / len(train_dataset)
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    model.eval()

    total_validation_loss = 0.0

    with torch.no_grad():

        for batch in validation_loader:

            batch_X = batch[0].to(device)

            reconstructed = model(batch_X)

            loss = criterion(
                reconstructed,
                batch_X
            )

            total_validation_loss += (
                loss.item() * batch_X.size(0)
            )

    average_validation_loss = (
        total_validation_loss /
        len(validation_dataset)
    )

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {average_train_loss:.6f} | "
        f"Validation Loss: {average_validation_loss:.6f}"
    )

# ============================================================
# SAVE MODEL
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "hidden_size": HIDDEN_SIZE,
        "latent_size": LATENT_SIZE,
        "num_layers": NUM_LAYERS,
        "sequence_length": X.shape[1]
    },
    MODEL_FILE
)

print("\n" + "=" * 60)
print("LSTM AUTOENCODER TRAINING COMPLETE")
print("=" * 60)

print("\nModel saved to:")
print(MODEL_FILE)

print("\nFinal training loss:", average_train_loss)
print("Final validation loss:", average_validation_loss)