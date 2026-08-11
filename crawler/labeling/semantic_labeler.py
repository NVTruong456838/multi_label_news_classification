import re

from crawler.labeling.keyword_rules import (
    assign_labels
)


SEMANTIC_RULES = {

    "education": [

        r"tuyển sinh",

        r"đào tạo",

        r"chương trình học",

        r"giáo viên",

        r"giảng viên",

        r"đại học",

        r"học phí",

        r"kỳ thi"

    ],


    "health": [

        r"chẩn đoán",

        r"điều trị",

        r"bệnh nhân",

        r"phòng khám",

        r"thuốc",

        r"dịch bệnh",

        r"y tế"

    ],


    "finance": [

        r"lãi suất",

        r"ngân hàng",

        r"thị trường",

        r"đầu tư",

        r"cổ phiếu",

        r"tỷ giá",

        r"lạm phát"

    ],


    "business": [

        r"doanh nghiệp",

        r"công ty",

        r"tập đoàn",

        r"sản xuất",

        r"kinh doanh",

        r"thương mại"

    ],


    "sports": [

        r"trận đấu",

        r"giải đấu",

        r"vận động viên",

        r"huấn luyện viên",

        r"thành tích"

    ],


    "travel": [

        r"du khách",

        r"khách sạn",

        r"điểm đến",

        r"tour",

        r"tham quan"

    ],


    "entertainment": [

        r"ca sĩ",

        r"diễn viên",

        r"bộ phim",

        r"âm nhạc",

        r"sân khấu"

    ],


    "world": [

        r"quốc tế",

        r"ngoại giao",

        r"tổng thống",

        r"thủ tướng",

        r"liên hợp quốc"

    ]

}



SEMANTIC_THRESHOLD = 1



def normalize_text(
    text
):

    if not text:

        return ""

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()



def semantic_score(
    text
):

    scores = {}


    for label, patterns in SEMANTIC_RULES.items():


        score = 0


        for pattern in patterns:


            if re.search(
                pattern,
                text
            ):

                score += 1



        scores[label] = score



    return scores



def assign_semantic_labels(
    text,
    max_labels=3
):

    text = normalize_text(
        text
    )


    scores = semantic_score(
        text
    )


    labels = []



    for label, score in sorted(

        scores.items(),

        key=lambda x: x[1],

        reverse=True

    ):


        if score >= SEMANTIC_THRESHOLD:

            labels.append(
                label
            )


        if len(labels) >= max_labels:

            break



    return labels



def combine_labels(
    text,
    max_labels=3
):


    keyword_labels = assign_labels(
        text,
        max_labels
    )


    semantic_labels = assign_semantic_labels(
        text,
        max_labels
    )


    final_labels = []



    for label in (

        keyword_labels

        +

        semantic_labels

    ):


        if label not in final_labels:

            final_labels.append(
                label
            )



    return final_labels[:max_labels]



def label_article_semantic(
    article
):


    text = (

        article.get(
            "title",
            ""
        )

        +

        " "

        +

        article.get(
            "content",
            ""
        )

    )



    article["labels"] = combine_labels(
        text
    )



    return article