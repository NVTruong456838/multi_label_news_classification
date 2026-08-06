from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss
)

def compute_metrics(y_true, y_pred):

    metrics = {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "precision":
            precision_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0
            ),

        "recall":
            recall_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0
            ),

        "micro_f1":
            f1_score(
                y_true,
                y_pred,
                average="micro"
            ),

        "macro_f1":
            f1_score(
                y_true,
                y_pred,
                average="macro"
            ),

        "hamming_loss":
            hamming_loss(
                y_true,
                y_pred
            )
    }

    return metrics