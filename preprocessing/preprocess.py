import os
import re
import html
import unicodedata

import pandas as pd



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


OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "news_cleaned.csv"
)



MIN_LENGTH = 50



def normalize_unicode(
    text
):

    text = unicodedata.normalize(
        "NFC",
        text
    )

    return text



def remove_html(
    text
):

    text = html.unescape(
        text
    )


    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )


    return text



def remove_special_character(
    text
):

    text = re.sub(

        r"[^a-zA-ZÀ-ỹ0-9\s]",

        " ",

        text

    )


    return text



def normalize_space(
    text
):

    text = re.sub(

        r"\s+",

        " ",

        text

    )


    return text.strip()



def clean_text(
    text
):

    if not isinstance(
        text,
        str
    ):

        return ""


    text = normalize_unicode(
        text
    )


    text = remove_html(
        text
    )


    text = text.lower()


    text = remove_special_character(
        text
    )


    text = normalize_space(
        text
    )


    return text



def load_dataset():

    if not os.path.exists(
        INPUT_FILE
    ):

        raise FileNotFoundError(
            INPUT_FILE
        )


    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )


    return df



def preprocess_dataset(
    df
):

    print(
        "Cleaning text..."
    )


    df["title_clean"] = df["title"].apply(
        clean_text
    )


    df["content_clean"] = df["content"].apply(
        clean_text
    )



    df["text"] = (

        df["title_clean"]

        +

        " "

        +

        df["content_clean"]

    )



    df = df[
        df["text"].str.len()
        >=
        MIN_LENGTH
    ]



    df = df.reset_index(
        drop=True
    )


    return df



def save_dataset(
    df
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



    print()

    print(
        "Saved:",
        OUTPUT_FILE
    )


    print(
        "Shape:",
        df.shape
    )



def main():


    print(
        "Loading dataset..."
    )


    df = load_dataset()



    print(
        "Before:",
        df.shape
    )



    df = preprocess_dataset(
        df
    )



    print(
        "After:",
        df.shape
    )



    save_dataset(
        df
    )



if __name__ == "__main__":

    main()