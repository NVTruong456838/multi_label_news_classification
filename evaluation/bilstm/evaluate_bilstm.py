import os
import sys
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

from models.bilstm_attention import (
    BiLSTMAttention
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

THRESHOLD = 0.5

EMBEDDING_DIM = 300

HIDDEN_DIM = 128

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits"
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bilstm",
    "bilstm_best.pt"
)

VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "vocab.pkl"
)

MLB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "mlb.pkl"
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "bilstm",
    "bilstm_test_results.csv"
)

print("=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

X_test = np.load(
    os.path.join(
        DATA_DIR,
        "X_test.npy"
    )
)

y_test = np.load(
    os.path.join(
        DATA_DIR,
        "y_test.npy"
    )
)

with open(
    VOCAB_PATH,
    "rb"
) as f:

    vocab = pickle.load(f)

with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)

NUM_LABELS = len(
    mlb.classes_
)

VOCAB_SIZE = len(
    vocab
)

print(
    f"Samples: {len(X_test)}"
)

model = BiLSTMAttention(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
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

    for sample in X_test:

        sample = torch.tensor(
            sample,
            dtype=torch.long
        ).unsqueeze(0)

        sample = sample.to(
            DEVICE
        )

        logits = model(
            sample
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
            y_test,
            all_preds
        ),

    "precision":
        precision_score(
            y_test,
            all_preds,
            average="micro",
            zero_division=0
        ),

    "recall":
        recall_score(
            y_test,
            all_preds,
            average="micro",
            zero_division=0
        ),

    "micro_f1":
        f1_score(
            y_test,
            all_preds,
            average="micro"
        ),

    "macro_f1":
        f1_score(
            y_test,
            all_preds,
            average="macro"
        ),

    "hamming_loss":
        hamming_loss(
            y_test,
            all_preds
        )
}

print("\n")
print("=" * 60)
print("BILSTM TEST RESULTS")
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