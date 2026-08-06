import torch
import torch.nn as nn


class Attention(nn.Module):

    def __init__(
        self,
        hidden_dim
    ):

        super().__init__()

        self.attention = nn.Linear(
            hidden_dim * 2,
            hidden_dim
        )

        self.context_vector = nn.Linear(
            hidden_dim,
            1,
            bias=False
        )

    def forward(
        self,
        outputs
    ):

        score = torch.tanh(
            self.attention(
                outputs
            )
        )

        score = self.context_vector(
            score
        )

        weights = torch.softmax(
            score,
            dim=1
        )

        context = torch.sum(
            weights * outputs,
            dim=1
        )

        return context, weights