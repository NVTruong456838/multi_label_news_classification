import os
import re

from bs4 import BeautifulSoup

from crawler.utils.text_utils import (
    clean_text
)

STOPWORDS_FILE = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )
    ),
    "preprocessing",
    "stopwords.txt"
)


def load_stopwords():

    if not os.path.exists(
        STOPWORDS_FILE
    ):
        return set()

    with open(
        STOPWORDS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        return set(
            line.strip()
            for line in f
            if line.strip()
        )


STOPWORDS = load_stopwords()


def remove_html(html):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    return soup.get_text(
        separator=" "
    )


def remove_scripts(html):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    for tag in soup(
        ["script", "style"]
    ):
        tag.decompose()

    return str(soup)


def remove_stopwords(text):

    words = text.split()

    words = [

        word

        for word in words

        if word not in STOPWORDS

    ]

    return " ".join(words)


def clean_article_text(text):

    text = remove_html(
        text
    )

    text = clean_text(
        text
    )

    text = remove_stopwords(
        text
    )

    return text


def clean_article(article):

    article["title"] = clean_article_text(
        article.get(
            "title",
            ""
        )
    )

    article["content"] = clean_article_text(
        article.get(
            "content",
            ""
        )
    )

    return article