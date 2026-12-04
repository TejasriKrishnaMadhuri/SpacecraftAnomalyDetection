from pathlib import Path
import copy
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "deep_learning"
ARTIFACT_DIR = ROOT / "models" / "deep_learning"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

data = np.load(DATA_DIR / "train_windows.npz")
X_train = torch.from_numpy(data["X_train"])
X_val = torch.from_numpy(data["X_validation"])

train_loader = DataLoader(
    TensorDataset(X_train),
    batch_size=64,
    shuffle=True,
)
val_loader = DataLoader(
    TensorDataset(X_val),
    batch_size=128,
    shuffle=False,
)

class LSTMPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence)

class LSTMAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(1, 16, batch_first=True)
        self.decoder = nn.LSTM(16, 16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        encoded, _ = self.encoder(x)
        decoded, _ = self.decoder(encoded)
        return self.output(decoded)

def train_model(name, model, mode):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = None
    patience = 3
    stale_epochs = 0
    history = []
    start = time.time()

    for epoch in range(1, 16):
        model.train()
        train_total = 0.0
        train_count = 0

        for (batch,) in train_loader:
            optimizer.zero_grad()

            if mode == "predict":
                inputs = batch[:, :-1, :]
                targets = batch[:, 1:, :]
            else:
                inputs = batch
                targets = batch

            predictions = model(inputs)
            loss = criterion(predictions, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_total += loss.item() * len(batch)
            train_count += len(batch)

        model.eval()
        val_total = 0.0
        val_count = 0

        with torch.no_grad():
            for (batch,) in val_loader:
                if mode == "predict":
                    inputs = batch[:, :-1, :]
                    targets = batch[:, 1:, :]
                else:
                    inputs = batch
                    targets = batch

                predictions = model(inputs)
                loss = criterion(predictions, targets)
                val_total += loss.item() * len(batch)
                val_count += len(batch)

        train_loss = train_total / train_count
        val_loss = val_total / val_count

        history.append({
            "model": name,
            "epoch": epoch,
            "train_mse": train_loss,
            "validation_mse": val_loss,
        })

        print(
            f"{name} | epoch {epoch:02d} | "
            f"train MSE {train_loss:.6f} | "
            f"validation MSE {val_loss:.6f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print(f"{name}: early stopping.")
            break

    if best_state is None:
        raise RuntimeError(f"No valid checkpoint produced for {name}")

    model.load_state_dict(best_state)
    checkpoint = ARTIFACT_DIR / f"{name.lower().replace(' ', '_')}.pt"
    torch.save({
        "model_state_dict": best_state,
        "model_name": name,
        "input_features": 1,
        "hidden_size": 16,
        "window_length": 64,
        "best_validation_mse": best_loss,
        "seed": 42,
    }, checkpoint)

    print(f"{name} best validation MSE: {best_loss:.6f}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Training time: {time.time() - start:.1f} seconds")

    return history

history = []
history += train_model("LSTM Predictor", LSTMPredictor(), "predict")
history += train_model("LSTM Autoencoder", LSTMAutoencoder(), "reconstruct")

history_path = ARTIFACT_DIR / "training_history.csv"
pd.DataFrame(history).to_csv(history_path, index=False)

assert (ARTIFACT_DIR / "lstm_predictor.pt").is_file()
assert (ARTIFACT_DIR / "lstm_autoencoder.pt").is_file()
assert len(history) >= 2
assert np.isfinite(pd.DataFrame(history)[["train_mse", "validation_mse"]]).all().all()

print("\nTraining history:", history_path)
print("LSTM PREDICTOR AND AUTOENCODER TRAINING PASSED.")