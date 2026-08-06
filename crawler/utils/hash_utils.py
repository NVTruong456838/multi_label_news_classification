import hashlib


def md5_hash(text):

    return hashlib.md5(
        text.encode("utf-8")
    ).hexdigest()


def sha256_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def article_hash(article):

    content = str(
        article.get("title", "")
    ) + str(
        article.get("content", "")
    )

    return md5_hash(content)


def url_hash(url):

    return md5_hash(url)