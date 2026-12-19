# src/models.py
"""PyTorch model for estimating turbofan RUL."""

import torch
import torch.nn as nn


class LSTMPredictor(nn.Module):
    """LSTM model for Remaining Useful Life (RUL) prediction."""

    def __init__(
        self, input_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.2
    ):
        super(LSTMPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # LSTM layer
        # batch_first=True means the input is (batch, seq, feature)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """Forward pass for the model."""
        # Initialize hidden states (h0, c0)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # Forward pass through the LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Use only the last time step to predict RUL
        out = self.fc(out[:, -1, :])
        return out
