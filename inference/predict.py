import os
import sys
import pickle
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


from models.bilstm_attention import (
    BiLSTMAttention
)

from models.bigru_attention import (
    BiGRUAttention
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


VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "vocab.pkl"
)


BILSTM_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bilstm",
    "bilstm_best.pt"
)


BIGRU_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "bigru",
    "bigru_best.pt"
)


PHOBERT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "phobert",
    "phobert_best.pt"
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



def load_checkpoint(
    model,
    path
):

    checkpoint = torch.load(
        path,
        map_location=DEVICE
    )


    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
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

    return model



bilstm = load_checkpoint(

    BiLSTMAttention(

        vocab_size=len(vocab),

        embedding_dim=300,

        hidden_dim=128,

        num_labels=len(label_names)

    ),

    BILSTM_PATH

)



bigru = load_checkpoint(

    BiGRUAttention(

        vocab_size=len(vocab),

        embedding_dim=300,

        hidden_dim=128,

        num_labels=len(label_names)

    ),

    BIGRU_PATH

)



tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


phobert = load_checkpoint(

    PhoBERTClassifier(

        num_labels=len(label_names)

    ),

    PHOBERT_PATH

)



def encode_sequence(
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



def decode_labels(
    probabilities
):

    result = []


    for label, score in zip(

        label_names,

        probabilities

    ):

        if score >= THRESHOLD:

            result.append(
                label
            )


    return result



def predict_bilstm(
    text
):

    inputs = encode_sequence(
        text
    ).to(DEVICE)


    with torch.no_grad():

        probs = torch.sigmoid(
            bilstm(inputs)
        )


    return decode_labels(

        probs.cpu().numpy()[0]

    )



def predict_bigru(
    text
):

    inputs = encode_sequence(
        text
    ).to(DEVICE)


    with torch.no_grad():

        probs = torch.sigmoid(
            bigru(inputs)
        )


    return decode_labels(

        probs.cpu().numpy()[0]

    )



def predict_phobert(
    text
):

    encoding = tokenizer(

        text,

        max_length=MAX_LEN,

        padding="max_length",

        truncation=True,

        return_tensors="pt"

    )


    input_ids = encoding[
        "input_ids"
    ].to(DEVICE)


    attention_mask = encoding[
        "attention_mask"
    ].to(DEVICE)



    with torch.no_grad():

        probs = torch.sigmoid(

            phobert(

                input_ids,

                attention_mask

            )

        )


    return decode_labels(

        probs.cpu().numpy()[0]

    )



def predict(
    text
):

    result = {

        "text":
            text,

        "BiLSTM":
            predict_bilstm(text),

        "BiGRU":
            predict_bigru(text),

        "PhoBERT":
            predict_phobert(text)

    }


    return result



if __name__ == "__main__":


    sample_text = """

    Giá vàng hôm nay tăng mạnh
    do ảnh hưởng từ thị trường
    tài chính thế giới.

    """


    result = predict(
        sample_text
    )


    print(
        "\nPrediction Result"
    )


    print(
        result
    )