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


from preprocessing.preprocess import (
    clean_text
)


from preprocessing.build_labels import (
    build_multilabel
)



RAW_DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "news_dataset.csv"
)


PROCESSED_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "news_cleaned.csv"
)


FINAL_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "multilabel_dataset.csv"
)



def test_raw_dataset_exists():

    assert os.path.exists(
        RAW_DATA_PATH
    )



def test_dataset_columns():

    df = pd.read_csv(
        RAW_DATA_PATH
    )


    required_columns = [

        "title",

        "content",

        "category",

        "url"

    ]


    for column in required_columns:

        assert column in df.columns



def test_clean_text():

    text = """

    Đây là một bài báo thử nghiệm!!!

    """


    result = clean_text(
        text
    )


    assert isinstance(
        result,
        str
    )


    assert len(
        result
    ) > 0



def test_build_label():

    sample = {

        "title":
            "Việt Nam thắng trận",

        "content":
            "Đội tuyển Việt Nam giành chiến thắng",

        "category":
            "sports"

    }


    labels = build_multilabel(
        sample
    )


    assert isinstance(
        labels,
        list
    )


    assert len(
        labels
    ) > 0



def test_final_dataset():

    assert os.path.exists(
        FINAL_PATH
    )


    df = pd.read_csv(
        FINAL_PATH
    )


    assert "text" in df.columns

    assert "labels" in df.columns