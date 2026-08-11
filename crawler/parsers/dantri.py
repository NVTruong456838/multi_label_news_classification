import requests

from bs4 import BeautifulSoup

from datetime import datetime


HEADERS = {

    "User-Agent":
    "Mozilla/5.0"

}


def parse_article(url):

    try:

        response = requests.get(

            url,

            headers=HEADERS,

            timeout=15

        )


        response.raise_for_status()


        soup = BeautifulSoup(

            response.text,

            "html.parser"

        )


        title = ""


        title_tag = soup.find(
            "h1"
        )


        if title_tag:

            title = title_tag.get_text(
                strip=True
            )


        content = []


        paragraphs = soup.select(

            ".singular-content p"

        )


        for p in paragraphs:


            text = p.get_text(

                strip=True

            )


            if text:

                content.append(
                    text
                )


        content = " ".join(
            content
        )


        return {

            "title":
                title,


            "content":
                content,


            "category":
                "unknown",


            "url":
                url,


            "publish_date":

                datetime.now().strftime(

                    "%Y-%m-%d"

                )

        }



    except Exception as e:


        print(

            "DanTri error:",

            e

        )


        return None