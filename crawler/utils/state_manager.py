import json
import os


STATE_FILE = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )
    ),
    "logs",
    "crawler_state.json"
)


def load_state():

    if not os.path.exists(
        STATE_FILE
    ):
        return {}

    try:

        with open(
            STATE_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except Exception:

        return {}


def save_state(state):

    os.makedirs(
        os.path.dirname(
            STATE_FILE
        ),
        exist_ok=True
    )

    with open(
        STATE_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            state,
            f,
            ensure_ascii=False,
            indent=4
        )


def get_last_page(source_name):

    state = load_state()

    return state.get(
        source_name,
        1
    )


def update_last_page(
    source_name,
    page
):

    state = load_state()

    state[source_name] = page

    save_state(state)


def reset_state():

    save_state({})