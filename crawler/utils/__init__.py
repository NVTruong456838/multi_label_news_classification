from .dedup import remove_duplicates

from .state_manager import (
    load_state,
    save_state,
    get_last_page,
    update_last_page,
    reset_state
)

from .cleaner import remove_html as clean_html

from .hash_utils import (
    article_hash
)

from .text_utils import (
    clean_text as normalize_text,
    remove_extra_spaces,
    remove_special_characters
)

from .helpers import (
    request_url as fetch_url,
    get_headers as get_random_headers
)


__all__ = [

    "remove_duplicates",

    "load_state",
    "save_state",
    "get_last_page",
    "update_last_page",
    "reset_state",

    "clean_html",

    "article_hash",

    "normalize_text",
    "remove_extra_spaces",
    "remove_special_characters",

    "fetch_url",
    "get_random_headers"

]