import os
import sys
import pickle
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(
    PROJECT_ROOT
)

from models.bilstm_attention import (
    BiLSTMAttention
)

from training.trainer_utils import (
    train_epoch,
    evaluate_epoch,
    save_checkpoint,
    EarlyStopping
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 32

EPOCHS = 20

LEARNING_RATE = 2e-4

EMBEDDING_DIM = 300

HIDDEN_DIM = 128

DROPOUT = 0.3

THRESHOLD = 0.5

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits"
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bilstm"
)

EVAL_DIR = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "bilstm"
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

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "bilstm_best.pt"
)

FINAL_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "bilstm_final.pt"
)

HISTORY_PATH = os.path.join(
    EVAL_DIR,
    "bilstm_history.csv"
)

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

os.makedirs(
    EVAL_DIR,
    exist_ok=True
)

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

X_train = np.load(
    os.path.join(
        DATA_DIR,
        "X_train.npy"
    )
)

X_val = np.load(
    os.path.join(
        DATA_DIR,
        "X_val.npy"
    )
)

y_train = np.load(
    os.path.join(
        DATA_DIR,
        "y_train.npy"
    )
)

y_val = np.load(
    os.path.join(
        DATA_DIR,
        "y_val.npy"
    )
)

print(
    f"Train: {X_train.shape}"
)

print(
    f"Validation: {X_val.shape}"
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

VOCAB_SIZE = len(
    vocab
)

NUM_LABELS = len(
    mlb.classes_
)

print(
    f"Vocabulary Size: {VOCAB_SIZE}"
)

print(
    f"Labels: {NUM_LABELS}"
)

class NewsDataset(Dataset):

    def __init__(
        self,
        texts,
        labels
    ):

        self.texts = texts
        self.labels = labels

    def __len__(self):

        return len(
            self.texts
        )

    def __getitem__(
        self,
        idx
    ):

        text = torch.tensor(
            self.texts[idx],
            dtype=torch.long
        )

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.float
        )

        return text, label

train_dataset = NewsDataset(
    X_train,
    y_train
)

val_dataset = NewsDataset(
    X_val,
    y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("=" * 60)
print("INITIALIZING MODEL")
print("=" * 60)

model = BiLSTMAttention(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_labels=NUM_LABELS,
    dropout=DROPOUT
)

model.to(
    DEVICE
)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

early_stopping = EarlyStopping(
    patience=3
)

history = []

best_f1 = 0.0

print("=" * 60)
print("START TRAINING")
print("=" * 60)

for epoch in range(
    EPOCHS
):

    print(
        f"\nEpoch [{epoch+1}/{EPOCHS}]"
    )

    train_loss = train_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=DEVICE
    )

    metrics = evaluate_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=DEVICE,
        threshold=THRESHOLD
    )

    print(
        f"Train Loss : {train_loss:.4f}"
    )

    print(
        f"Val Loss   : {metrics['loss']:.4f}"
    )

    print(
        f"Accuracy   : {metrics['accuracy']:.4f}"
    )

    print(
        f"Precision  : {metrics['precision']:.4f}"
    )

    print(
        f"Recall     : {metrics['recall']:.4f}"
    )

    print(
        f"F1 Score   : {metrics['f1']:.4f}"
    )

    history.append({

        "epoch":
            epoch + 1,

        "train_loss":
            train_loss,

        "val_loss":
            metrics["loss"],

        "accuracy":
            metrics["accuracy"],

        "precision":
            metrics["precision"],

        "recall":
            metrics["recall"],

        "f1":
            metrics["f1"]
    })

    if metrics["f1"] > best_f1:

        best_f1 = metrics["f1"]

        save_checkpoint(
            model,
            BEST_MODEL_PATH
        )

        print(
            "Best model saved."
        )

    stop = early_stopping(
        metrics["f1"]
    )

    if stop:

        print(
            "\nEarly stopping triggered."
        )

        break

torch.save(
    model.state_dict(),
    FINAL_MODEL_PATH
)

pd.DataFrame(
    history
).to_csv(
    HISTORY_PATH,
    index=False
)

print("\n" + "=" * 60)
print("TRAINING FINISHED")
print("=" * 60)

print(
    f"Best F1 Score : {best_f1:.4f}"
)

print(
    f"Best Model    : {BEST_MODEL_PATH}"
)

print(
    f"Final Model   : {FINAL_MODEL_PATH}"
)

print(
    f"History File  : {HISTORY_PATH}"
)