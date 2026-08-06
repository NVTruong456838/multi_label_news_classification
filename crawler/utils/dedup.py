from crawler.utils.hash_utils import (
    article_hash
)


def remove_duplicates(articles):

    unique_articles = []

    seen_hashes = set()

    for article in articles:

        current_hash = article_hash(
            article
        )

        if current_hash not in seen_hashes:

            seen_hashes.add(
                current_hash
            )

            unique_articles.append(
                article
            )

    return unique_articles