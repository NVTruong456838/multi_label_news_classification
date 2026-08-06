import os
import sys
import ast
import pickle
import numpy as np
import pandas as pd

import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss
)

from transformers import (
    AutoTokenizer
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

sys.path.append(
    PROJECT_ROOT
)

from models.phobert_classifier import (
    PhoBERTClassifier
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MODEL_NAME = "vinai/phobert-base"

MAX_LEN = 256

THRESHOLD = 0.5

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "phobert",
    "test.csv"
)

MLB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "mlb.pkl"
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "phobert",
    "phobert_best.pt"
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "phobert",
    "phobert_test_results.csv"
)

print("=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

df = pd.read_csv(
    TEST_PATH
)

with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)

df["labels"] = df[
    "labels"
].apply(
    ast.literal_eval
)

y_true = mlb.transform(
    df["labels"]
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

NUM_LABELS = len(
    mlb.classes_
)

model = PhoBERTClassifier(
    num_labels=NUM_LABELS
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    model.load_state_dict(
        checkpoint
    )

model.to(
    DEVICE
)

model.eval()

print("Model Loaded")

all_preds = []

with torch.no_grad():

    for text in df["text"]:

        encoding = tokenizer(
            str(text),
            max_length=MAX_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encoding[
            "input_ids"
        ].to(DEVICE)

        attention_mask = encoding[
            "attention_mask"
        ].to(DEVICE)

        logits = model(
            input_ids,
            attention_mask
        )

        probs = torch.sigmoid(
            logits
        )

        preds = (
            probs > THRESHOLD
        ).int()

        all_preds.append(
            preds.cpu().numpy()[0]
        )

all_preds = np.array(
    all_preds
)

results = {

    "accuracy":
        accuracy_score(
            y_true,
            all_preds
        ),

    "precision":
        precision_score(
            y_true,
            all_preds,
            average="micro",
            zero_division=0
        ),

    "recall":
        recall_score(
            y_true,
            all_preds,
            average="micro",
            zero_division=0
        ),

    "micro_f1":
        f1_score(
            y_true,
            all_preds,
            average="micro"
        ),

    "macro_f1":
        f1_score(
            y_true,
            all_preds,
            average="macro"
        ),

    "hamming_loss":
        hamming_loss(
            y_true,
            all_preds
        )
}

print("\n")
print("=" * 60)
print("PHOBERT TEST RESULTS")
print("=" * 60)

for metric, value in results.items():

    print(
        f"{metric:<15}: {value:.4f}"
    )

os.makedirs(
    os.path.dirname(
        OUTPUT_PATH
    ),
    exist_ok=True
)

pd.DataFrame(
    [results]
).to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:")
print(OUTPUT_PATH)