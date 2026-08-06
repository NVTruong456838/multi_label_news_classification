import os
import sys

import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    MultiLabelBinarizer
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(
    PROJECT_ROOT
)

from crawler.labeling.keyword_rules import (
    keyword_labeling
)

from crawler.labeling.semantic_labeler import (
    semantic_labeling
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "news_cleaned.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "multilabel_dataset.csv"
)

LABEL_MATRIX_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "label_matrix.npy"
)

LABEL_CLASSES_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "label_classes.csv"
)


def generate_labels(text):

    keyword_labels = set(
        keyword_labeling(text)
    )

    semantic_labels = set(
        semantic_labeling(text)
    )

    labels = list(
        keyword_labels |
        semantic_labels
    )

    return labels


def load_dataset():

    return pd.read_csv(
        INPUT_FILE
    )


def assign_labels(df):

    print(
        "Generating labels..."
    )

    df["labels"] = df["text"].apply(
        generate_labels
    )

    return df


def remove_empty_labels(df):

    before = len(df)

    df = df[
        df["labels"].apply(
            lambda x: len(x) > 0
        )
    ]

    after = len(df)

    print(
        f"Removed {before - after} unlabeled samples"
    )

    return df


def build_label_matrix(df):

    mlb = MultiLabelBinarizer()

    label_matrix = mlb.fit_transform(
        df["labels"]
    )

    return (
        mlb,
        label_matrix
    )


def save_outputs(
    df,
    mlb,
    label_matrix
):

    os.makedirs(
        os.path.dirname(
            OUTPUT_FILE
        ),
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    np.save(
        LABEL_MATRIX_FILE,
        label_matrix
    )

    pd.DataFrame({

        "label":
            mlb.classes_

    }).to_csv(

        LABEL_CLASSES_FILE,

        index=False,

        encoding="utf-8-sig"
    )

    print(
        f"Saved: {OUTPUT_FILE}"
    )

    print(
        f"Saved: {LABEL_MATRIX_FILE}"
    )

    print(
        f"Saved: {LABEL_CLASSES_FILE}"
    )


def show_statistics(
    mlb,
    label_matrix
):

    print("\nLabel Statistics")

    for idx, label in enumerate(
        mlb.classes_
    ):

        count = label_matrix[
            :,
            idx
        ].sum()

        print(
            f"{label:<15} {count}"
        )


def main():

    print("=" * 60)
    print("BUILD LABELS")
    print("=" * 60)

    df = load_dataset()

    print(
        f"Dataset shape: {df.shape}"
    )

    df = assign_labels(df)

    df = remove_empty_labels(df)

    mlb, label_matrix = (
        build_label_matrix(df)
    )

    save_outputs(
        df,
        mlb,
        label_matrix
    )

    show_statistics(
        mlb,
        label_matrix
    )

    print(
        "\nBuild labels completed."
    )


if __name__ == "__main__":

    main()