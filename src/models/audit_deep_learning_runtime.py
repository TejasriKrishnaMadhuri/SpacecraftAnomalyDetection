import time
import torch
from torch import nn

torch.set_num_threads(2)
torch.manual_seed(42)

print("PyTorch:", torch.__version__)
print("Device: CPU")
print("CPU threads:", torch.get_num_threads())

batch_size = 32
sequence_length = 64
input_size = 1
hidden_size = 16

x = torch.randn(batch_size, sequence_length, input_size)
target = torch.randn(batch_size, sequence_length, input_size)

class LSTMPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, input_size)

    def forward(self, values):
        encoded, _ = self.lstm(values)
        return self.output(encoded)

class LSTMAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, input_size)

    def forward(self, values):
        encoded, _ = self.encoder(values)
        decoded, _ = self.decoder(encoded)
        return self.output(decoded)

for name, model in [
    ("LSTM predictor", LSTMPredictor()),
    ("LSTM autoencoder", LSTMAutoencoder()),
]:
    start = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    prediction = model(x)
    loss = nn.MSELoss()(prediction, target)
    loss.backward()
    optimizer.step()

    gradients_valid = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )

    assert prediction.shape == target.shape
    assert torch.isfinite(loss).item()
    assert gradients_valid

    print(f"\n{name}:")
    print("  Output shape:", tuple(prediction.shape))
    print("  Initial loss:", round(loss.item(), 6))
    print("  Gradients finite:", gradients_valid)
    print("  Forward/backward time:", round(time.time() - start, 3), "seconds")

print("\nDEEP LEARNING RUNTIME CHECK PASSED.")