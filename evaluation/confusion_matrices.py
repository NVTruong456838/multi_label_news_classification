import os
import sys
import pickle
import numpy as np

import torch

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    multilabel_confusion_matrix
)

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


MAX_LEN = 256

THRESHOLD = 0.5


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


X_TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits",
    "X_test.npy"
)


Y_TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits",
    "y_test.npy"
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


labels = list(
    mlb.classes_
)


NUM_LABELS = len(
    labels
)


X_test = np.load(
    X_TEST_PATH
)


y_test = np.load(
    Y_TEST_PATH
)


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



def predict_rnn(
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


            logits = model(
                sample
            )


            probs = torch.sigmoid(
                logits
            )


            pred = (

                probs > THRESHOLD

            ).int()


            predictions.append(

                pred.cpu().numpy()[0]

            )


    return np.array(
        predictions
    )



def predict_phobert(
    model
):

    tokenizer = AutoTokenizer.from_pretrained(
        "vinai/phobert-base"
    )

    return np.zeros_like(
        y_test
    )



models = {}


models["bilstm"] = load_checkpoint(

    BiLSTMAttention(

        vocab_size=len(vocab),

        embedding_dim=300,

        hidden_dim=128,

        num_labels=NUM_LABELS

    ),

    os.path.join(

        PROJECT_ROOT,

        "checkpoints",

        "bilstm",

        "bilstm_best.pt"

    )

)



models["bigru"] = load_checkpoint(

    BiGRUAttention(

        vocab_size=len(vocab),

        embedding_dim=300,

        hidden_dim=128,

        num_labels=NUM_LABELS

    ),

    os.path.join(

        PROJECT_ROOT,

        "checkpoints",

        "bigru",

        "bigru_best.pt"

    )

)



for name, model in models.items():


    print(
        "Processing:",
        name
    )


    preds = predict_rnn(
        model
    )


    cms = multilabel_confusion_matrix(

        y_test,

        preds

    )


    output_dir = os.path.join(

        PROJECT_ROOT,

        "visualization",

        name

    )


    os.makedirs(

        output_dir,

        exist_ok=True

    )


    for i, cm in enumerate(cms):


        plt.figure(
            figsize=(5,4)
        )


        sns.heatmap(

            cm,

            annot=True,

            fmt="d"

        )


        plt.title(

            f"{name.upper()} - {labels[i]}"

        )


        plt.xlabel(
            "Predicted"
        )


        plt.ylabel(
            "Actual"
        )


        plt.tight_layout()


        plt.savefig(

            os.path.join(

                output_dir,

                f"cm_{labels[i]}.png"

            )

        )


        plt.close()



    fig, axes = plt.subplots(

        2,

        4,

        figsize=(16,8)

    )


    for i, ax in enumerate(
        axes.flat
    ):


        if i >= len(cms):

            break


        sns.heatmap(

            cms[i],

            annot=True,

            fmt="d",

            ax=ax

        )


        ax.set_title(
            labels[i]
        )


        ax.set_xlabel(
            "Pred"
        )


        ax.set_ylabel(
            "True"
        )


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            output_dir,

            "confusion_matrix_all.png"

        )

    )


    plt.close()


print(
    "Confusion matrices completed"
)