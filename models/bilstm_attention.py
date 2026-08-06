import torch
import torch.nn as nn

from models.attention import Attention


class BiLSTMAttention(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_labels,
        dropout=0.3
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(
            hidden_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.fc = nn.Linear(
            hidden_dim * 2,
            num_labels
        )

    def forward(
        self,
        x
    ):

        embedded = self.embedding(
            x
        )

        outputs, _ = self.lstm(
            embedded
        )

        context, weights = (
            self.attention(
                outputs
            )
        )

        context = self.dropout(
            context
        )

        logits = self.fc(
            context
        )

        return logits