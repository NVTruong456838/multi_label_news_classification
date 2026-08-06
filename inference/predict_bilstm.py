import os
import sys
import pickle
import torch


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(
    PROJECT_ROOT
)


from models.bilstm_attention import (
    BiLSTMAttention
)


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


MAX_LEN = 256

THRESHOLD = 0.5


MLB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "mlb.pkl"
)


VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "vocab.pkl"
)


MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bilstm",
    "bilstm_best.pt"
)


with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)


label_names = list(
    mlb.classes_
)


with open(
    VOCAB_PATH,
    "rb"
) as f:

    vocab = pickle.load(f)



model = BiLSTMAttention(

    vocab_size=len(vocab),

    embedding_dim=300,

    hidden_dim=128,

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

    tokens = str(text).lower().split()


    ids = [

        vocab.get(

            token,

            1

        )

        for token in tokens

    ]


    ids = ids[:MAX_LEN]


    ids += [

        0

    ] * (

        MAX_LEN - len(ids)

    )


    return torch.tensor(

        [ids],

        dtype=torch.long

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

    input_ids = encode_text(
        text
    )


    input_ids = input_ids.to(
        DEVICE
    )


    with torch.no_grad():

        logits = model(
            input_ids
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

    Đội tuyển Việt Nam giành chiến thắng
    trong trận đấu quan trọng tại vòng loại.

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