import os
import sys
import pickle
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

import torch

from sklearn.metrics import (
    f1_score
)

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


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


MODELS = [

    "bilstm",

    "bigru"

]


THRESHOLDS = np.arange(
    0.1,
    0.95,
    0.05
)


MAX_LEN = 256


DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits"
)


VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "vocab.pkl"
)


MLB_PATH = os.path.join(
    PROJECT_ROOT,
    "training",
    "mlb.pkl"
)


with open(
    VOCAB_PATH,
    "rb"
) as f:

    vocab = pickle.load(f)


with open(
    MLB_PATH,
    "rb"
) as f:

    mlb = pickle.load(f)


label_count = len(
    mlb.classes_
)


X_test = np.load(
    os.path.join(
        DATA_DIR,
        "X_test.npy"
    )
)


y_test = np.load(
    os.path.join(
        DATA_DIR,
        "y_test.npy"
    )
)


def load_model(
    model_name
):

    if model_name == "bilstm":

        model = BiLSTMAttention(

            vocab_size=len(vocab),

            embedding_dim=300,

            hidden_dim=128,

            num_labels=label_count
        )


        path = os.path.join(

            PROJECT_ROOT,

            "checkpoints",

            "bilstm",

            "bilstm_best.pt"

        )


    elif model_name == "bigru":

        model = BiGRUAttention(

            vocab_size=len(vocab),

            embedding_dim=300,

            hidden_dim=128,

            num_labels=label_count
        )


        path = os.path.join(

            PROJECT_ROOT,

            "checkpoints",

            "bigru",

            "bigru_best.pt"

        )


    checkpoint = torch.load(

        path,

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


    return model



def predict_probability(
    model
):

    predictions = []


    with torch.no_grad():


        for sample in X_test:


            sample = torch.tensor(

                sample,

                dtype=torch.long

            ).unsqueeze(0)


            sample = sample.to(
                DEVICE
            )


            output = model(
                sample
            )


            prob = torch.sigmoid(
                output
            )


            predictions.append(

                prob.cpu().numpy()[0]

            )


    return np.array(
        predictions
    )



for model_name in MODELS:


    print(
        f"Processing {model_name}"
    )


    model = load_model(
        model_name
    )


    probabilities = predict_probability(
        model
    )


    scores = []


    for threshold in THRESHOLDS:


        preds = (

            probabilities >= threshold

        ).astype(int)


        score = f1_score(

            y_test,

            preds,

            average="micro"

        )


        scores.append(
            score
        )


    result = pd.DataFrame({

        "threshold":
            THRESHOLDS,

        "micro_f1":
            scores

    })


    output_csv = os.path.join(

        PROJECT_ROOT,

        "evaluation",

        model_name,

        "threshold_optimization.csv"

    )


    result.to_csv(

        output_csv,

        index=False

    )


    best_index = np.argmax(
        scores
    )


    best_threshold = THRESHOLDS[
        best_index
    ]


    print(
        "Best threshold:",
        best_threshold
    )


    output_img = os.path.join(

        PROJECT_ROOT,

        "visualization",

        model_name,

        "threshold_optimization.png"

    )


    os.makedirs(

        os.path.dirname(output_img),

        exist_ok=True

    )


    plt.figure(
        figsize=(8,5)
    )


    plt.plot(

        THRESHOLDS,

        scores,

        marker="o"

    )


    plt.xlabel(
        "Threshold"
    )


    plt.ylabel(
        "Micro F1"
    )


    plt.title(

        f"{model_name.upper()} Threshold Optimization"

    )


    plt.grid(
        True
    )


    plt.savefig(
        output_img
    )


    plt.close()


print(
    "Threshold optimization completed"
)