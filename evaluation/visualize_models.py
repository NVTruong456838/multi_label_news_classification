import os
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODEL_RESULT_FILE = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "comparison",
    "model_comparison.csv"
)


PREDICTION_FILE = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "comparison",
    "prediction_comparison.csv"
)


OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "visualization",
    "comparison"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


def create_metric_chart():

    df = pd.read_csv(
        MODEL_RESULT_FILE
    )

    metrics = [

        "accuracy",

        "precision",

        "recall",

        "micro_f1",

        "macro_f1"

    ]

    models = df["model"]


    x = range(
        len(models)
    )


    width = 0.15


    plt.figure(
        figsize=(12, 6)
    )


    for i, metric in enumerate(metrics):

        values = df[metric]

        positions = [

            value + i * width

            for value in x

        ]

        plt.bar(

            positions,

            values,

            width,

            label=metric

        )


    plt.xticks(

        [

            value + width * 2

            for value in x

        ],

        models

    )


    plt.ylabel(
        "Score"
    )


    plt.ylim(
        0,
        1
    )


    plt.title(
        "Model Metrics Comparison"
    )


    plt.legend()

    plt.grid(
        axis="y"
    )


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            OUTPUT_DIR,

            "model_comparison.png"

        )

    )


    plt.close()



def create_prediction_examples():

    if not os.path.exists(
        PREDICTION_FILE
    ):

        return


    df = pd.read_csv(
        PREDICTION_FILE
    )


    df = df.head(
        10
    )


    fig, ax = plt.subplots(
        figsize=(14, 8)
    )


    ax.axis(
        "off"
    )


    text = ""


    for index, row in df.iterrows():

        text += (

            f"Example {index + 1}\n"

            f"True: {row['true_labels']}\n"

            f"BiLSTM: {row['bilstm_labels']}\n"

            f"BiGRU: {row['bigru_labels']}\n"

            f"PhoBERT: {row['phobert_labels']}\n\n"

        )


    ax.text(

        0,

        1,

        text,

        verticalalignment="top",

        fontsize=10

    )


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            OUTPUT_DIR,

            "prediction_examples.png"

        )

    )


    plt.close()



def create_f1_chart():

    df = pd.read_csv(
        MODEL_RESULT_FILE
    )


    plt.figure(
        figsize=(8, 5)
    )


    plt.plot(

        df["model"],

        df["micro_f1"],

        marker="o",

        label="Micro F1"

    )


    plt.plot(

        df["model"],

        df["macro_f1"],

        marker="s",

        label="Macro F1"

    )


    plt.ylabel(
        "F1 Score"
    )


    plt.ylim(
        0,
        1
    )


    plt.title(
        "F1 Score Comparison"
    )


    plt.legend()


    plt.grid(
        True
    )


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            OUTPUT_DIR,

            "metrics_comparison.png"

        )

    )


    plt.close()



def main():

    create_metric_chart()

    create_prediction_examples()

    create_f1_chart()


    print(
        "Model visualization completed"
    )


    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":

    main()