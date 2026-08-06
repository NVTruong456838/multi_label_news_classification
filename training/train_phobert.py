import os
import sys
import ast
import pickle
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader
)

from transformers import (
    AutoTokenizer,
    AdamW
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(
    PROJECT_ROOT
)

from models.phobert_classifier import (
    PhoBERTClassifier
)

from training.trainer_utils import (
    save_checkpoint,
    EarlyStopping
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MODEL_NAME = "vinai/phobert-base"

MAX_LEN = 256

BATCH_SIZE = 8

EPOCHS = 5

LEARNING_RATE = 2e-5

TRAIN_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "phobert",
    "train.csv"
)

VAL_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "phobert",
    "val.csv"
)

MLB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "mlb.pkl"
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "phobert"
)

EVAL_DIR = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "phobert"
)

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "phobert_best.pt"
)

FINAL_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "phobert_final.pt"
)

HISTORY_PATH = os.path.join(
    EVAL_DIR,
    "phobert_history.csv"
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

df_train = pd.read_csv(
    TRAIN_PATH
)

df_val = pd.read_csv(
    VAL_PATH
)

with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)

df_train["labels"] = df_train[
    "labels"
].apply(
    ast.literal_eval
)

df_val["labels"] = df_val[
    "labels"
].apply(
    ast.literal_eval
)

y_train = mlb.transform(
    df_train["labels"]
)

y_val = mlb.transform(
    df_val["labels"]
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

class PhoBERTDataset(
    Dataset
):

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

        encoding = tokenizer(
            str(
                self.texts[idx]
            ),
            max_length=MAX_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {

            "input_ids":
                encoding[
                    "input_ids"
                ].squeeze(0),

            "attention_mask":
                encoding[
                    "attention_mask"
                ].squeeze(0),

            "labels":
                torch.tensor(
                    self.labels[idx],
                    dtype=torch.float
                )
        }

train_dataset = PhoBERTDataset(
    df_train["text"].values,
    y_train
)

val_dataset = PhoBERTDataset(
    df_val["text"].values,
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

model = PhoBERTClassifier(
    num_labels=len(
        mlb.classes_
    )
)

model.to(
    DEVICE
)

criterion = nn.BCEWithLogitsLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

early_stopping = EarlyStopping(
    patience=2
)

history = []

best_loss = 999

for epoch in range(
    EPOCHS
):

    print(
        f"\nEpoch {epoch+1}/{EPOCHS}"
    )

    model.train()

    train_loss = 0

    for batch in train_loader:

        input_ids = batch[
            "input_ids"
        ].to(DEVICE)

        attention_mask = batch[
            "attention_mask"
        ].to(DEVICE)

        labels = batch[
            "labels"
        ].to(DEVICE)

        optimizer.zero_grad()

        outputs = model(
            input_ids,
            attention_mask
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(
        train_loader
    )

    model.eval()

    val_loss = 0

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch[
                "input_ids"
            ].to(DEVICE)

            attention_mask = batch[
                "attention_mask"
            ].to(DEVICE)

            labels = batch[
                "labels"
            ].to(DEVICE)

            outputs = model(
                input_ids,
                attention_mask
            )

            loss = criterion(
                outputs,
                labels
            )

            val_loss += loss.item()

    val_loss /= len(
        val_loader
    )

    history.append({

        "epoch":
            epoch + 1,

        "train_loss":
            train_loss,

        "val_loss":
            val_loss
    })

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Val Loss: {val_loss:.4f}"
    )

    if val_loss < best_loss:

        best_loss = val_loss

        save_checkpoint(
            model,
            BEST_MODEL_PATH
        )

        print(
            "Best model saved."
        )

    if early_stopping(
        -val_loss
    ):

        print(
            "Early stopping."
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

print("\nTraining Finished.")

print(
    f"Best Validation Loss: {best_loss:.4f}"
)