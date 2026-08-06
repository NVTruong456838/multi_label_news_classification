import os
import ast
import pickle

import numpy as np
import pandas as pd

from collections import Counter

from sklearn.model_selection import (
    train_test_split
)

from sklearn.preprocessing import (
    MultiLabelBinarizer
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "multilabel_dataset.csv"
)

SPLIT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits"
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

MAX_LEN = 256

MIN_FREQ = 2


def tokenize(text):

    return str(text).lower().split()


def build_vocab(texts):

    counter = Counter()

    for text in texts:

        counter.update(
            tokenize(text)
        )

    vocab = {

        "<PAD>": 0,
        "<UNK>": 1

    }

    for word, freq in (
        counter.items()
    ):

        if freq >= MIN_FREQ:

            vocab[word] = (
                len(vocab)
            )

    return vocab


def text_to_ids(
    text,
    vocab
):

    tokens = tokenize(
        text
    )

    ids = [

        vocab.get(
            token,
            1
        )

        for token in tokens

    ]

    ids = ids[:MAX_LEN]

    ids += [0] * (
        MAX_LEN - len(ids)
    )

    return ids


def load_dataset():

    df = pd.read_csv(
        INPUT_FILE
    )

    df["labels"] = (
        df["labels"]
        .apply(
            ast.literal_eval
        )
    )

    return df


def save_pickle(
    obj,
    path
):

    with open(
        path,
        "wb"
    ) as f:

        pickle.dump(
            obj,
            f
        )


def save_arrays(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test
):

    os.makedirs(
        SPLIT_DIR,
        exist_ok=True
    )

    np.save(
        os.path.join(
            SPLIT_DIR,
            "X_train.npy"
        ),
        X_train
    )

    np.save(
        os.path.join(
            SPLIT_DIR,
            "X_val.npy"
        ),
        X_val
    )

    np.save(
        os.path.join(
            SPLIT_DIR,
            "X_test.npy"
        ),
        X_test
    )

    np.save(
        os.path.join(
            SPLIT_DIR,
            "y_train.npy"
        ),
        y_train
    )

    np.save(
        os.path.join(
            SPLIT_DIR,
            "y_val.npy"
        ),
        y_val
    )

    np.save(
        os.path.join(
            SPLIT_DIR,
            "y_test.npy"
        ),
        y_test
    )


def main():

    print("=" * 60)
    print("BUILD DATASET")
    print("=" * 60)

    df = load_dataset()

    print(
        f"Samples: {len(df)}"
    )

    vocab = build_vocab(
        df["text"]
    )

    print(
        f"Vocabulary Size: {len(vocab)}"
    )

    X = np.array([

        text_to_ids(
            text,
            vocab
        )

        for text in df["text"]

    ])

    mlb = MultiLabelBinarizer()

    y = mlb.fit_transform(
        df["labels"]
    )

    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )
    )

    X_val, X_test, y_val, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            random_state=42
        )
    )

    save_pickle(
        vocab,
        VOCAB_PATH
    )

    save_pickle(
        mlb,
        MLB_PATH
    )

    save_arrays(
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )

    print()

    print(
        f"Train: {len(X_train)}"
    )

    print(
        f"Val: {len(X_val)}"
    )

    print(
        f"Test: {len(X_test)}"
    )

    print()

    print(
        f"Saved: {VOCAB_PATH}"
    )

    print(
        f"Saved: {MLB_PATH}"
    )

    print(
        "Dataset build completed."
    )


if __name__ == "__main__":

    main()