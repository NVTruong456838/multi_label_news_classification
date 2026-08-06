import os
import sys


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


sys.path.append(
    PROJECT_ROOT
)


from crawler.parsers.vnexpress import (
    parse_article
)



def test_parser_return_data():

    url = (
        "https://vnexpress.net/"
    )


    result = parse_article(
        url
    )


    assert result is not None



def test_article_structure():

    url = (
        "https://vnexpress.net/"
    )


    article = parse_article(
        url
    )


    required_fields = [

        "title",

        "content",

        "url",

        "category"

    ]


    for field in required_fields:

        assert field in article



def test_content_not_empty():

    url = (
        "https://vnexpress.net/"
    )


    article = parse_article(
        url
    )


    assert len(
        article["content"]
    ) > 0