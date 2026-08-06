import numpy as np

from sentence_transformers import (
    SentenceTransformer
)

from crawler.configs.keywords import (
    LABEL_KEYWORDS
)

MODEL_NAME = (
    "paraphrase-multilingual-MiniLM-L12-v2"
)

SIMILARITY_THRESHOLD = 0.35

model = SentenceTransformer(
    MODEL_NAME
)


def cosine_similarity(
    vec1,
    vec2
):

    numerator = np.dot(
        vec1,
        vec2
    )

    denominator = (
        np.linalg.norm(vec1)
        *
        np.linalg.norm(vec2)
    )

    if denominator == 0:
        return 0.0

    return numerator / denominator


def build_label_representations():

    label_embeddings = {}

    for label, keywords in LABEL_KEYWORDS.items():

        sentence = " ".join(
            keywords
        )

        embedding = model.encode(
            sentence
        )

        label_embeddings[label] = embedding

    return label_embeddings


LABEL_EMBEDDINGS = (
    build_label_representations()
)


def semantic_labeling(
    text,
    threshold=SIMILARITY_THRESHOLD
):

    text_embedding = model.encode(
        str(text)
    )

    labels = []

    for label, label_embedding in (
        LABEL_EMBEDDINGS.items()
    ):

        score = cosine_similarity(
            text_embedding,
            label_embedding
        )

        if score >= threshold:

            labels.append(label)

    return labels


def semantic_labeling_with_scores(
    text
):

    text_embedding = model.encode(
        str(text)
    )

    scores = {}

    for label, label_embedding in (
        LABEL_EMBEDDINGS.items()
    ):

        score = cosine_similarity(
            text_embedding,
            label_embedding
        )

        scores[label] = round(
            float(score),
            4
        )

    return scores