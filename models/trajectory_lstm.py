from __future__ import annotations

import torch
from torch import nn


class TrajectoryLSTM(nn.Module):
    """LSTM decoder that predicts future object centers from observed centers."""

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.decoder_cell = nn.LSTMCell(input_size=input_size, hidden_size=hidden_size)
        self.output = nn.Linear(hidden_size, 2)

    def forward(
        self,
        observed: torch.Tensor,
        future_steps: int,
        teacher_forcing: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        _, (hidden, cell) = self.encoder(observed)
        h_t = hidden[-1]
        c_t = cell[-1]
        decoder_input = observed[:, -1, :]
        predictions: list[torch.Tensor] = []
        for step in range(future_steps):
            h_t, c_t = self.decoder_cell(decoder_input, (h_t, c_t))
            next_point = self.output(h_t)
            predictions.append(next_point)
            use_teacher = (
                teacher_forcing is not None
                and teacher_forcing_ratio > 0
                and torch.rand((), device=observed.device).item() < teacher_forcing_ratio
            )
            decoder_input = teacher_forcing[:, step, :] if use_teacher else next_point
        return torch.stack(predictions, dim=1)


def constant_velocity_forecast(
    observed: list[tuple[float, float]],
    future_steps: int = 12,
) -> list[tuple[float, float]]:
    """Useful fallback before the LSTM checkpoint is trained."""
    if len(observed) < 2:
        return observed[-1:] * future_steps if observed else []
    x0, y0 = observed[-2]
    x1, y1 = observed[-1]
    dx, dy = x1 - x0, y1 - y0
    return [(x1 + dx * step, y1 + dy * step) for step in range(1, future_steps + 1)]

