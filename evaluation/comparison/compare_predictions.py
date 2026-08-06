import os
import sys
import ast
import pickle
import pandas as pd
import numpy as np
import torch

from transformers import AutoTokenizer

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

from models.bilstm_attention import BiLSTMAttention
from models.bigru_attention import BiGRUAttention
from models.phobert_classifier import PhoBERTClassifier

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MAX_LEN = 256

THRESHOLD = 0.5

SAMPLE_SIZE = 100

TEST_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "phobert",
    "test.csv"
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

BILSTM_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bilstm",
    "bilstm_best.pt"
)

BIGRU_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bigru",
    "bigru_best.pt"
)

PHOBERT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "phobert",
    "phobert_best.pt"
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "comparison",
    "prediction_comparison.csv"
)

with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)

label_names = list(
    mlb.classes_
)

with open(
    VOCAB_PATH,
    "rb"
) as f:

    vocab = pickle.load(f)

df = pd.read_csv(
    TEST_FILE
)

df["labels"] = df[
    "labels"
].apply(
    ast.literal_eval
)

df = df.sample(
    min(
        SAMPLE_SIZE,
        len(df)
    ),
    random_state=42
)

# LOAD BILSTM

bilstm = BiLSTMAttention(
    vocab_size=len(vocab),
    embedding_dim=300,
    hidden_dim=128,
    num_labels=len(label_names)
)

checkpoint = torch.load(
    BILSTM_PATH,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):
    bilstm.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    bilstm.load_state_dict(
        checkpoint
    )

bilstm.to(DEVICE)
bilstm.eval()

# LOAD BIGRU

bigru = BiGRUAttention(
    vocab_size=len(vocab),
    embedding_dim=300,
    hidden_dim=128,
    num_labels=len(label_names)
)

checkpoint = torch.load(
    BIGRU_PATH,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):
    bigru.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    bigru.load_state_dict(
        checkpoint
    )

bigru.to(DEVICE)
bigru.eval()

# LOAD PHOBERT

tokenizer = AutoTokenizer.from_pretrained(
    "vinai/phobert-base"
)

phobert = PhoBERTClassifier(
    num_labels=len(label_names)
)

checkpoint = torch.load(
    PHOBERT_PATH,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):
    phobert.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    phobert.load_state_dict(
        checkpoint
    )

phobert.to(DEVICE)
phobert.eval()

def encode_sequence(text):

    tokens = str(text).lower().split()

    ids = [
        vocab.get(token, 1)
        for token in tokens
    ]

    ids = ids[:MAX_LEN]

    ids += [0] * (
        MAX_LEN - len(ids)
    )

    return torch.tensor(
        [ids],
        dtype=torch.long
    )

def decode_labels(probabilities):

    labels = []

    for label, score in zip(
        label_names,
        probabilities
    ):
        if score >= THRESHOLD:
            labels.append(label)

    return labels

results = []

for _, row in df.iterrows():

    text = str(
        row["text"]
    )

    true_labels = row[
        "labels"
    ]

    # BILSTM

    seq = encode_sequence(
        text
    ).to(DEVICE)

    with torch.no_grad():

        probs = torch.sigmoid(
            bilstm(seq)
        )

    bilstm_labels = decode_labels(
        probs.cpu().numpy()[0]
    )

    # BIGRU

    with torch.no_grad():

        probs = torch.sigmoid(
            bigru(seq)
        )

    bigru_labels = decode_labels(
        probs.cpu().numpy()[0]
    )

    # PHOBERT

    encoding = tokenizer(
        text,
        max_length=MAX_LEN,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    with torch.no_grad():

        probs = torch.sigmoid(
            phobert(
                encoding["input_ids"].to(DEVICE),
                encoding["attention_mask"].to(DEVICE)
            )
        )

    phobert_labels = decode_labels(
        probs.cpu().numpy()[0]
    )

    results.append({

        "text":
            text[:300],

        "true_labels":
            ", ".join(true_labels),

        "bilstm_labels":
            ", ".join(bilstm_labels),

        "bigru_labels":
            ", ".join(bigru_labels),

        "phobert_labels":
            ", ".join(phobert_labels)
    })

results = pd.DataFrame(
    results
)

os.makedirs(
    os.path.dirname(
        OUTPUT_PATH
    ),
    exist_ok=True
)

results.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print(
    results.head(20)
)

print(
    f"\nSaved: {OUTPUT_PATH}"
)