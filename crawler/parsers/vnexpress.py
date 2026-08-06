import requests
from bs4 import BeautifulSoup
from crawler.utils.cleaner import clean_text
from crawler.utils.helpers import (
    get_headers
)

BASE_URL = "https://vnexpress.net"

def get_article_links(
    category_url,
    max_pages=10
):

    links = []
    for page in range(
        1,
        max_pages + 1
    ):
        try:
            url = (
                f"{category_url}-p{page}"
            )

            response = requests.get(
                url,
                headers=get_headers(),
                timeout=15
            )

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            articles = soup.select(
                "h3.title-news a"
            )

            for article in articles:
                link = article.get(
                    "href"
                )
                if link:
                    links.append(
                        link
                    )

        except Exception as e:
            print(e)

    return list(
        set(links)
    )

def parse_article(url):
    try:
        response = requests.get(
            url,
            headers=get_headers(),
            timeout=15
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        title = soup.find(
            "h1",
            class_="title-detail"
        )

        title = (
            title.get_text(
                strip=True
            )
            if title
            else ""
        )

        paragraphs = soup.select(
            "article.fck_detail p"
        )

        content = " ".join(

            p.get_text(
                strip=True
            )

            for p in paragraphs
        )

        content = clean_text(
            content
        )

        return {

            "title":
                title,

            "content":
                content,

            "url":
                url,

            "source":
                "vnexpress"
        }

    except Exception as e:
        print(e)
        return None