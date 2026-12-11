import torch
from torch import nn


class DigitClassifier(nn.Module):
    def __init__(self, hidden_size : int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(64, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 100),
            nn.ReLU(),
            nn.Linear(100, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 10)
        )

    def forward(self, X : torch.Tensor) -> torch.Tensor:
        result = self.layers(X)
        return result

if __name__ == "__main__":

    model = DigitClassifier()
    X = torch.randn(32, 64)
    outputs = model(X)

    print(outputs.shape)