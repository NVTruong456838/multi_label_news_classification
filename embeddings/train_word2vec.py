import os

import pandas as pd

from gensim.models import Word2Vec
from gensim.models import KeyedVectors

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
    "embeddings"
)

VECTOR_SIZE = 300
WINDOW = 5
MIN_COUNT = 2
WORKERS = 4
EPOCHS = 20


def tokenize(text):

    return str(text).lower().split()


def load_sentences():

    df = pd.read_csv(
        INPUT_FILE
    )

    sentences = [

        tokenize(text)

        for text in df["text"]

    ]

    return sentences


def main():

    print("=" * 60)
    print("TRAIN WORD2VEC")
    print("=" * 60)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    sentences = load_sentences()

    print(
        f"Sentences: {len(sentences)}"
    )

    model = Word2Vec(

        sentences=sentences,

        vector_size=VECTOR_SIZE,

        window=WINDOW,

        min_count=MIN_COUNT,

        workers=WORKERS,

        epochs=EPOCHS
    )

    model_path = os.path.join(
        OUTPUT_DIR,
        "word2vec.model"
    )

    kv_path = os.path.join(
        OUTPUT_DIR,
        "word_vectors.kv"
    )

    model.save(
        model_path
    )

    model.wv.save(
        kv_path
    )

    print()

    print(
        f"Vocabulary Size: {len(model.wv)}"
    )

    print(
        f"Embedding Dim: {VECTOR_SIZE}"
    )

    print()

    print(
        f"Saved: {model_path}"
    )

    print(
        f"Saved: {kv_path}"
    )

    print()

    print(
        "Word2Vec training completed."
    )


if __name__ == "__main__":

    main()