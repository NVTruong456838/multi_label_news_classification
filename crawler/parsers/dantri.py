import requests
from bs4 import BeautifulSoup
from crawler.utils.cleaner import clean_text
from crawler.utils.helpers import (
    get_headers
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

        title = soup.find("h1")

        title = (
            title.get_text(
                strip=True
            )
            if title
            else ""
        )

        paragraphs = soup.select(
            ".singular-content p"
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
                "dantri"
        }

    except Exception as e:
        print(e)
        return None