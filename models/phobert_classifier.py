import torch
import torch.nn as nn

from transformers import AutoModel

MODEL_NAME = "vinai/phobert-base"


class PhoBERTClassifier(nn.Module):

    def __init__(
        self,
        num_labels,
        dropout=0.3
    ):

        super().__init__()

        self.encoder = (
            AutoModel.from_pretrained(
                MODEL_NAME
            )
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            768,
            num_labels
        )

    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_output = (
            outputs.last_hidden_state[
                :,
                0,
                :
            ]
        )

        cls_output = self.dropout(
            cls_output
        )

        logits = self.classifier(
            cls_output
        )

        return logits