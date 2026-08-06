import os
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODELS = [
    "bilstm",
    "bigru",
    "phobert"
]

for model_name in MODELS:

    history_path = os.path.join(
        PROJECT_ROOT,
        "evaluation",
        model_name,
        f"{model_name}_history.csv"
    )

    if not os.path.exists(
        history_path
    ):
        print(
            f"Missing: {history_path}"
        )
        continue

    df = pd.read_csv(
        history_path
    )

    output_dir = os.path.join(
        PROJECT_ROOT,
        "visualization",
        model_name
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output_path = os.path.join(
        output_dir,
        "training_curve.png"
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        df["epoch"],
        df["train_loss"],
        marker="o",
        label="Train Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    if "micro_f1" in df.columns:

        plt.plot(
            df["epoch"],
            df["micro_f1"],
            marker="s",
            label="Micro F1"
        )

    plt.title(
        f"{model_name.upper()} Training Curve"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Value"
    )

    plt.grid(
        linestyle="--",
        alpha=0.5
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )