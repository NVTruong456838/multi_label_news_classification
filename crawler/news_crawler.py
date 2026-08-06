import os
import sys
import pandas as pd

from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(PROJECT_ROOT)

from crawler.parsers.vnexpress import parse_article as parse_vnexpress
from crawler.parsers.vietnamnet import parse_article as parse_vietnamnet
from crawler.parsers.thanhnien import parse_article as parse_thanhnien
from crawler.parsers.tuoitre import parse_article as parse_tuoitre
from crawler.parsers.dantri import parse_article as parse_dantri

from crawler.utils.dedup import remove_duplicates

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "news_dataset.csv"
)

TARGET_ARTICLES = 5000
SAVE_EVERY = 100
MAX_WORKERS = 20

NEWS_SOURCES = [
    (parse_vnexpress, "https://vnexpress.net/"),
    (parse_vietnamnet, "https://vietnamnet.vn/"),
    (parse_thanhnien, "https://thanhnien.vn/"),
    (parse_tuoitre, "https://tuoitre.vn/"),
    (parse_dantri, "https://dantri.com.vn/")
]


def crawl_article(parser, url):
    try:
        return parser(url)

    except Exception as e:
        print(f"Error: {url}")
        print(e)

        return None


def save_articles(articles):
    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    pd.DataFrame(articles).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )


def build_tasks():
    tasks = []

    for parser, source_url in NEWS_SOURCES:
        tasks.append(
            (parser, source_url)
        )

    return tasks


def main():
    articles = []

    tasks = build_tasks()

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = [
            executor.submit(
                crawl_article,
                parser,
                url
            )
            for parser, url in tasks
        ]

        for future in as_completed(futures):

            result = future.result()

            if result is not None:
                articles.append(result)

            if (
                len(articles) > 0
                and len(articles) % SAVE_EVERY == 0
            ):
                save_articles(articles)

                print(
                    f"Saved {len(articles)} articles"
                )

            if len(articles) >= TARGET_ARTICLES:
                break

    articles = remove_duplicates(
        articles
    )

    save_articles(articles)

    print()
    print(f"Total Articles : {len(articles)}")
    print(f"Output File    : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()