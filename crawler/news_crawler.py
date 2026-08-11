import os
import sys
import time
import random
import importlib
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


sys.path.append(
    PROJECT_ROOT
)


from crawler.configs.sources import SOURCES

from crawler.utils.article_link_collector import (
    collect_links
)

from crawler.utils.dedup import (
    remove_duplicates
)



OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "news_dataset.csv"
)


TARGET_ARTICLES = 5000

SAVE_EVERY = 100

MAX_WORKERS = 20

MAX_LINK_PER_CATEGORY = 500

MAX_PAGES = 20



def load_parser(
    parser_name
):

    module = importlib.import_module(

        f"crawler.parsers.{parser_name}"

    )


    return module.parse_article



def crawl_article(
    parser,
    url,
    category
):

    try:

        time.sleep(
            random.uniform(
                0.3,
                1
            )
        )


        article = parser(
            url
        )


        if article:

            article["category"] = category


        return article



    except Exception as e:

        print(
            "Article error:",
            url,
            e
        )


        return None



def save_articles(
    articles
):

    os.makedirs(

        os.path.dirname(
            OUTPUT_FILE
        ),

        exist_ok=True

    )


    df = pd.DataFrame(
        articles
    )


    df.to_csv(

        OUTPUT_FILE,

        index=False,

        encoding="utf-8-sig"

    )



def build_tasks():


    tasks = []


    print(
        "\nCollecting article links...\n"
    )


    for source in SOURCES:


        parser = load_parser(
            source["parser"]
        )


        print(
            "SOURCE:",
            source["name"]
        )


        for category in source["categories"]:


            category_name = category["name"]

            category_url = category["url"]



            links = collect_links(

                category_url,

                source["domain"],

                max_links=MAX_LINK_PER_CATEGORY,

                max_pages=MAX_PAGES

            )


            print(

                category_name,

                ":",

                len(links)

            )



            for link in links:


                tasks.append(

                    (

                        parser,

                        link,

                        category_name

                    )

                )



    return tasks



def main():


    tasks = build_tasks()



    print()

    print(
        "Total crawl tasks:",
        len(tasks)
    )



    articles = []



    with ThreadPoolExecutor(

        max_workers=MAX_WORKERS

    ) as executor:



        futures = []


        for parser, url, category in tasks:


            future = executor.submit(

                crawl_article,

                parser,

                url,

                category

            )


            futures.append(
                future
            )



        for future in as_completed(
            futures
        ):


            result = future.result()



            if result:


                articles.append(
                    result
                )



            count = len(
                articles
            )


            print(

                "Collected:",

                count

            )



            if (

                count % SAVE_EVERY == 0

                and

                count > 0

            ):


                save_articles(
                    articles
                )


                print(

                    "Saved:",

                    count

                )



            if count >= TARGET_ARTICLES:

                break



    print()

    print(
        "Removing duplicates..."
    )


    articles = remove_duplicates(
        articles
    )



    save_articles(
        articles
    )



    print()

    print(
        "Total Articles:",
        len(articles)
    )


    print(
        "Output:",
        OUTPUT_FILE
    )



if __name__ == "__main__":

    main()