import os
import sys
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


from models.bigru_attention import (
    BiGRUAttention
)


from models.phobert_classifier import (
    PhoBERTClassifier
)



VOCAB_SIZE = 10000

EMBEDDING_DIM = 300

HIDDEN_DIM = 128

NUM_LABELS = 8

MAX_LEN = 256



DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)



def test_bilstm_initialization():

    model = BiLSTMAttention(

        vocab_size=VOCAB_SIZE,

        embedding_dim=EMBEDDING_DIM,

        hidden_dim=HIDDEN_DIM,

        num_labels=NUM_LABELS

    )


    assert model is not None



def test_bilstm_forward():

    model = BiLSTMAttention(

        vocab_size=VOCAB_SIZE,

        embedding_dim=EMBEDDING_DIM,

        hidden_dim=HIDDEN_DIM,

        num_labels=NUM_LABELS

    )


    model.to(
        DEVICE
    )


    input_ids = torch.randint(

        0,

        VOCAB_SIZE,

        (

            4,

            MAX_LEN

        )

    )


    output = model(
        input_ids.to(DEVICE)
    )


    assert output.shape == (

        4,

        NUM_LABELS

    )



def test_bigru_forward():

    model = BiGRUAttention(

        vocab_size=VOCAB_SIZE,

        embedding_dim=EMBEDDING_DIM,

        hidden_dim=HIDDEN_DIM,

        num_labels=NUM_LABELS

    )


    model.to(
        DEVICE
    )


    input_ids = torch.randint(

        0,

        VOCAB_SIZE,

        (

            4,

            MAX_LEN

        )

    )


    output = model(

        input_ids.to(DEVICE)

    )


    assert output.shape == (

        4,

        NUM_LABELS

    )



def test_phobert_forward():

    model = PhoBERTClassifier(

        num_labels=NUM_LABELS

    )


    model.to(
        DEVICE
    )


    input_ids = torch.randint(

        0,

        64000,

        (

            2,

            MAX_LEN

        )

    )


    attention_mask = torch.ones(

        (

            2,

            MAX_LEN

        )

    )



    output = model(

        input_ids.to(DEVICE),

        attention_mask.to(DEVICE)

    )


    assert output.shape == (

        2,

        NUM_LABELS

    )