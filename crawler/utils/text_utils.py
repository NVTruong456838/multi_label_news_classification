import re
import unicodedata


def normalize_unicode(text):

    return unicodedata.normalize(
        "NFC",
        str(text)
    )


def lowercase_text(text):

    return str(text).lower()


def remove_extra_spaces(text):

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def remove_special_characters(text):

    text = re.sub(
        r"[^\w\sÀ-ỹ]",
        " ",
        text
    )

    return remove_extra_spaces(
        text
    )


def remove_numbers(text):

    return re.sub(
        r"\d+",
        "",
        text
    )


def clean_text(text):

    text = normalize_unicode(
        text
    )

    text = lowercase_text(
        text
    )

    text = remove_special_characters(
        text
    )

    text = remove_extra_spaces(
        text
    )

    return text