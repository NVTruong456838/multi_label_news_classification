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


from inference.predict_bilstm import (
    predict as predict_bilstm
)


from inference.predict_bigru import (
    predict as predict_bigru
)


from inference.predict_phobert import (
    predict as predict_phobert
)



TEST_TEXT = """

Đội tuyển Việt Nam giành chiến thắng
trong trận đấu quan trọng.

"""



def test_bilstm_prediction():

    labels, scores = predict_bilstm(
        TEST_TEXT
    )


    assert isinstance(
        labels,
        list
    )


    assert isinstance(
        scores,
        dict
    )



def test_bigru_prediction():

    labels, scores = predict_bigru(
        TEST_TEXT
    )


    assert isinstance(
        labels,
        list
    )


    assert isinstance(
        scores,
        dict
    )



def test_phobert_prediction():

    labels, scores = predict_phobert(
        TEST_TEXT
    )


    assert isinstance(
        labels,
        list
    )


    assert isinstance(
        scores,
        dict
    )



def test_prediction_score_range():

    labels, scores = predict_bilstm(
        TEST_TEXT
    )


    for label, score in scores.items():

        assert 0 <= score <= 1



def test_prediction_labels():

    labels, scores = predict_bilstm(
        TEST_TEXT
    )


    for label in labels:

        assert label in scores