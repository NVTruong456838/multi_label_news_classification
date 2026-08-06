import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)


def train_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device
):

    model.train()

    total_loss = 0

    for inputs, labels in dataloader:

        inputs = inputs.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return (
        total_loss
        /
        len(dataloader)
    )


def evaluate_epoch(
    model,
    dataloader,
    criterion,
    device,
    threshold=0.5
):

    model.eval()

    total_loss = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for inputs, labels in dataloader:

            inputs = inputs.to(device)

            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()

            probs = torch.sigmoid(
                outputs
            )

            preds = (
                probs > threshold
            ).float()

            all_preds.extend(
                preds.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    metrics = compute_metrics(
        all_labels,
        all_preds
    )

    metrics["loss"] = (
        total_loss
        /
        len(dataloader)
    )

    return metrics


def compute_metrics(
    y_true,
    y_pred
):

    return {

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

        "f1":
            f1_score(
                y_true,
                y_pred,
                average="micro"
            )
    }


def save_checkpoint(
    model,
    path
):

    torch.save(
        model.state_dict(),
        path
    )


class EarlyStopping:

    def __init__(
        self,
        patience=3
    ):

        self.patience = patience

        self.best_score = None

        self.counter = 0

        self.stop = False

    def __call__(
        self,
        score
    ):

        if (
            self.best_score is None
            or
            score > self.best_score
        ):

            self.best_score = score

            self.counter = 0

        else:

            self.counter += 1

            if (
                self.counter
                >= self.patience
            ):

                self.stop = True

        return self.stop