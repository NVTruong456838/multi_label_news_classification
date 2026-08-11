from crawler.configs.keywords import (
    LABEL_KEYWORDS,
    SECONDARY_KEYWORDS
)


PRIMARY_WEIGHT = 2

SECONDARY_WEIGHT = 1


MIN_SCORE = 2



def normalize_text(
    text
):

    if not text:

        return ""

    return text.lower()



def count_keywords(
    text,
    keywords
):

    score = 0


    for keyword in keywords:


        keyword = keyword.lower()


        if keyword in text:

            score += 1



    return score



def calculate_label_score(
    text
):

    text = normalize_text(
        text
    )


    scores = {}



    for label in LABEL_KEYWORDS:


        primary_score = count_keywords(

            text,

            LABEL_KEYWORDS[label]

        )


        secondary_score = count_keywords(

            text,

            SECONDARY_KEYWORDS.get(
                label,
                []
            )

        )



        total_score = (

            primary_score * PRIMARY_WEIGHT

            +

            secondary_score * SECONDARY_WEIGHT

        )



        scores[label] = total_score



    return scores



def assign_labels(
    text,
    max_labels=3
):


    scores = calculate_label_score(
        text
    )


    sorted_labels = sorted(

        scores.items(),

        key=lambda x: x[1],

        reverse=True

    )



    labels = []



    for label, score in sorted_labels:


        if score >= MIN_SCORE:


            labels.append(
                label
            )


        if len(labels) >= max_labels:

            break



    return labels



def label_article(
    article
):


    text = (

        article.get(
            "title",
            ""
        )

        +

        " "

        +

        article.get(
            "content",
            ""
        )

    )


    labels = assign_labels(
        text
    )


    article["labels"] = labels



    return article