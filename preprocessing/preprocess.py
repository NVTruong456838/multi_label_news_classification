import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(
    PROJECT_ROOT
)

from crawler.utils.text_utils import (
    clean_text
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "news_dataset.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "news_cleaned.csv"
)

MIN_CONTENT_LENGTH = 80


def load_dataset():

    print(
        f"Loading: {INPUT_FILE}"
    )

    return pd.read_csv(
        INPUT_FILE
    )


def remove_missing_values(df):

    df = df.dropna(
        subset=[
            "title",
            "content"
        ]
    )

    return df


def remove_duplicate_articles(df):

    before = len(df)

    df = df.drop_duplicates(
        subset=[
            "title",
            "content"
        ]
    )

    after = len(df)

    print(
        f"Removed {before - after} duplicates"
    )

    return df


def build_text_column(df):

    df["text"] = (

        df["title"].astype(str)

        + " "

        + df["content"].astype(str)

    )

    return df


def clean_dataset(df):

    df["text"] = df["text"].apply(
        clean_text
    )

    return df


def filter_short_articles(df):

    before = len(df)

    df = df[

        df["text"].str.len()

        >= MIN_CONTENT_LENGTH

    ]

    after = len(df)

    print(
        f"Removed {before - after} short articles"
    )

    return df


def save_dataset(df):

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

    print(
        f"Saved: {OUTPUT_FILE}"
    )


def main():

    print("=" * 60)
    print("PREPROCESSING DATA")
    print("=" * 60)

    df = load_dataset()

    print(
        f"Original shape: {df.shape}"
    )

    df = remove_missing_values(
        df
    )

    df = remove_duplicate_articles(
        df
    )

    df = build_text_column(
        df
    )

    df = clean_dataset(
        df
    )

    df = filter_short_articles(
        df
    )

    print(
        f"Final shape: {df.shape}"
    )

    save_dataset(df)

    print(
        "\nPreprocessing completed."
    )


if __name__ == "__main__":

    main()