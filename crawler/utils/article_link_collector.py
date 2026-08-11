import time
import random
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin


HEADERS = {
    "User-Agent":
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
}


REQUEST_TIMEOUT = 15

MAX_RETRIES = 3



def request_page(url):

    for attempt in range(
        MAX_RETRIES
    ):

        try:

            response = requests.get(
                url,
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            return response.text


        except Exception as e:

            print(
                f"Request failed {attempt + 1}/{MAX_RETRIES}:",
                url
            )

            time.sleep(
                random.uniform(
                    1,
                    3
                )
            )


    return None



def normalize_url(
    url,
    domain
):

    if not url:

        return None


    url = url.strip()


    if url.startswith(
        "//"
    ):

        return "https:" + url


    if url.startswith(
        "/"
    ):

        return urljoin(
            domain,
            url
        )


    return url



def is_article_url(
    url
):

    if not url:

        return False


    blacklist = [

        "/video",

        "/photo",

        "/anh",

        "/tag",

        "/podcast",

        "/infographic",

        "/lien-he"

    ]


    for item in blacklist:

        if item in url:

            return False


    return True



def parse_links(
    html,
    domain
):

    links = []


    soup = BeautifulSoup(
        html,
        "html.parser"
    )


    for a in soup.find_all(
        "a",
        href=True
    ):


        url = normalize_url(
            a["href"],
            domain
        )


        if not url:

            continue


        if not url.startswith(
            domain
        ):

            continue


        if not is_article_url(
            url
        ):

            continue


        if url not in links:

            links.append(
                url
            )


    return links



def build_page_url(
    category_url,
    page
):

    if page == 1:

        return category_url


    return (
        category_url
        +
        "-p"
        +
        str(page)
    )



def collect_links(
    category_url,
    domain,
    max_links=500,
    max_pages=10
):


    article_links = []


    for page in range(
        1,
        max_pages + 1
    ):


        if len(article_links) >= max_links:

            break



        page_url = build_page_url(
            category_url,
            page
        )


        print(
            "Crawling:",
            page_url
        )


        html = request_page(
            page_url
        )


        if not html:

            continue



        links = parse_links(
            html,
            domain
        )


        for link in links:


            if link not in article_links:

                article_links.append(
                    link
                )


            if len(article_links) >= max_links:

                break



        time.sleep(
            random.uniform(
                0.5,
                1.5
            )
        )



    return article_links