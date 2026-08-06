import os
import ast

import pandas as pd

from sklearn.model_selection import (
    train_test_split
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

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "phobert"
)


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


def save_split(
    df,
    filename
):

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Saved: {path}"
    )


def main():

    print("=" * 60)
    print("BUILD PHOBERT DATASET")
    print("=" * 60)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    df = load_dataset()

    print(
        f"Total Samples: {len(df)}"
    )

    train_df, temp_df = (
        train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            shuffle=True
        )
    )

    val_df, test_df = (
        train_test_split(
            temp_df,
            test_size=0.5,
            random_state=42
        )
    )

    save_split(
        train_df,
        "train.csv"
    )

    save_split(
        val_df,
        "val.csv"
    )

    save_split(
        test_df,
        "test.csv"
    )

    print()

    print(
        f"Train: {len(train_df)}"
    )

    print(
        f"Validation: {len(val_df)}"
    )

    print(
        f"Test: {len(test_df)}"
    )

    print()

    print(
        "PhoBERT dataset build completed."
    )


if __name__ == "__main__":

    main()