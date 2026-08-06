import time
import random
import requests


def get_headers():

    return {

        "User-Agent":
            "Mozilla/5.0"
    }


def sleep_random():

    time.sleep(

        random.uniform(
            0.2,
            0.8
        )
    )


def request_url(

    url,

    timeout=15
):

    try:

        response = requests.get(

            url,

            headers=get_headers(),

            timeout=timeout
        )

        response.raise_for_status()

        return response.text

    except Exception as e:

        print(
            f"Request error: {url}"
        )

        print(e)

        return None