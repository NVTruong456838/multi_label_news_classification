import os
import sys
import torch

from transformers import AutoTokenizer


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(
    PROJECT_ROOT
)


from models.phobert_classifier import (
    PhoBERTClassifier
)


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


MODEL_NAME = "vinai/phobert-base"


MAX_LEN = 256

THRESHOLD = 0.5


MLB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "mlb.pkl"
)


MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "phobert",
    "phobert_best.pt"
)


import pickle


with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)


label_names = list(
    mlb.classes_
)



tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)



model = PhoBERTClassifier(

    num_labels=len(label_names)

)



checkpoint = torch.load(

    MODEL_PATH,

    map_location=DEVICE

)



if (

    isinstance(checkpoint, dict)

    and

    "model_state_dict" in checkpoint

):

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

else:

    model.load_state_dict(
        checkpoint
    )



model.to(
    DEVICE
)


model.eval()



def encode_text(
    text
):

    encoding = tokenizer(

        text,

        max_length=MAX_LEN,

        truncation=True,

        padding="max_length",

        return_tensors="pt"

    )


    input_ids = encoding[
        "input_ids"
    ]


    attention_mask = encoding[
        "attention_mask"
    ]


    return (

        input_ids,

        attention_mask

    )



def decode_prediction(
    probabilities
):

    predictions = []


    for label, score in zip(

        label_names,

        probabilities

    ):

        if score >= THRESHOLD:

            predictions.append(
                label
            )


    return predictions



def predict(
    text
):

    input_ids, attention_mask = encode_text(
        text
    )


    input_ids = input_ids.to(
        DEVICE
    )


    attention_mask = attention_mask.to(
        DEVICE
    )


    with torch.no_grad():

        logits = model(

            input_ids,

            attention_mask

        )


        probabilities = torch.sigmoid(
            logits
        )


    probabilities = (

        probabilities

        .cpu()

        .numpy()[0]

    )


    labels = decode_prediction(
        probabilities
    )


    scores = {

        label:

            float(score)

        for label, score in zip(

            label_names,

            probabilities

        )

    }


    return labels, scores



if __name__ == "__main__":


    text = """

    Chính phủ đưa ra chính sách mới
    nhằm phát triển nền kinh tế số
    trong tương lai.

    """


    labels, scores = predict(
        text
    )


    print(
        "Predicted labels:"
    )


    print(
        labels
    )


    print(
        "\nProbability:"
    )


    for label, score in scores.items():

        print(
            f"{label:<15}: {score:.4f}"
        )