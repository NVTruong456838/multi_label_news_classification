import os
import sys

import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


sys.path.append(
    PROJECT_ROOT
)


from crawler.labeling.semantic_labeler import (
    label_article_semantic
)



RAW_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "news_dataset.csv"
)


OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "final"
)


OUTPUT_DATASET = os.path.join(
    OUTPUT_DIR,
    "multilabel_dataset.csv"
)


OUTPUT_LABELS = os.path.join(
    OUTPUT_DIR,
    "label_classes.csv"
)


OUTPUT_MATRIX = os.path.join(
    OUTPUT_DIR,
    "label_matrix.npy"
)



MIN_CONTENT_LENGTH = 100



def load_data():

    if not os.path.exists(
        RAW_FILE
    ):

        raise FileNotFoundError(
            RAW_FILE
        )


    df = pd.read_csv(
        RAW_FILE,
        encoding="utf-8-sig"
    )


    return df



def clean_data(
    df
):

    df = df.dropna(
        subset=[
            "title",
            "content"
        ]
    )


    df["content"] = df["content"].astype(
        str
    )


    df = df[
        df["content"].str.len()
        >=
        MIN_CONTENT_LENGTH
    ]


    df = df.drop_duplicates(
        subset=[
            "url"
        ]
    )


    df = df.reset_index(
        drop=True
    )


    return df



def generate_labels(
    df
):

    labels = []


    print(
        "Generating labels..."
    )


    for index, row in df.iterrows():


        article = {

            "title":
                row["title"],

            "content":
                row["content"]

        }


        result = label_article_semantic(
            article
        )


        labels.append(
            result["labels"]
        )


        if index % 100 == 0:

            print(
                f"Processed {index}/{len(df)}"
            )


    return labels



def save_results(
    df,
    labels
):


    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    df["labels"] = labels



    df = df[
        df["labels"].apply(
            lambda x: len(x) > 0
        )
    ]



    mlb = MultiLabelBinarizer()


    label_matrix = mlb.fit_transform(

        df["labels"]

    )



    label_classes = pd.DataFrame(

        {

            "label":
                mlb.classes_

        }

    )



    df.to_csv(

        OUTPUT_DATASET,

        index=False,

        encoding="utf-8-sig"

    )



    label_classes.to_csv(

        OUTPUT_LABELS,

        index=False,

        encoding="utf-8-sig"

    )



    np.save(

        OUTPUT_MATRIX,

        label_matrix

    )



    print()

    print(
        "Dataset:",
        df.shape
    )


    print(
        "Labels:",
        list(
            mlb.classes_
        )
    )


    print(
        "Matrix:",
        label_matrix.shape
    )



def main():

    print(
        "Loading dataset..."
    )


    df = load_data()


    print(
        "Raw shape:",
        df.shape
    )



    df = clean_data(
        df
    )


    print(
        "After cleaning:",
        df.shape
    )



    labels = generate_labels(
        df
    )


    save_results(

        df,

        labels

    )



if __name__ == "__main__":

    main()