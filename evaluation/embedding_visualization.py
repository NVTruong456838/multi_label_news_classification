import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


DATASET_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "multilabel_dataset.csv"
)

MODEL_RESULT_PATH = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "comparison",
    "model_comparison.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "visualization"
)

DATASET_DIR = os.path.join(
    OUTPUT_DIR,
    "dataset"
)

COMPARISON_DIR = os.path.join(
    OUTPUT_DIR,
    "comparison"
)


os.makedirs(
    DATASET_DIR,
    exist_ok=True
)

os.makedirs(
    COMPARISON_DIR,
    exist_ok=True
)


def create_label_distribution():

    df = pd.read_csv(
        DATASET_PATH
    )

    label_count = {}

    for labels in df["labels"]:

        labels = (
            str(labels)
            .replace("[", "")
            .replace("]", "")
            .replace("'", "")
        )

        for label in labels.split(","):

            label = label.strip()

            if label:

                label_count[label] = (
                    label_count.get(
                        label,
                        0
                    )
                    +
                    1
                )

    label_df = pd.DataFrame(
        {
            "label":
                list(label_count.keys()),

            "count":
                list(label_count.values())
        }
    )

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=label_df,
        x="label",
        y="count"
    )

    plt.title(
        "Dataset Label Distribution"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            DATASET_DIR,
            "label_distribution.png"
        )
    )

    plt.close()



def create_wordcloud():

    df = pd.read_csv(
        DATASET_PATH
    )

    text = " ".join(
        df["text"]
        .astype(str)
    )

    wordcloud = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        max_words=200
    ).generate(
        text
    )

    plt.figure(
        figsize=(15, 8)
    )

    plt.imshow(
        wordcloud
    )

    plt.axis(
        "off"
    )

    plt.title(
        "Vietnamese News WordCloud"
    )

    plt.savefig(
        os.path.join(
            DATASET_DIR,
            "wordcloud.png"
        )
    )

    plt.close()



def create_model_comparison():

    if not os.path.exists(
        MODEL_RESULT_PATH
    ):
        return

    df = pd.read_csv(
        MODEL_RESULT_PATH
    )

    metrics = [

        "accuracy",

        "precision",

        "recall",

        "micro_f1",

        "macro_f1"

    ]

    data = df[
        [
            "model"
        ]
        +
        metrics
    ]

    data = data.set_index(
        "model"
    )

    plt.figure(
        figsize=(12, 6)
    )

    data.plot(
        kind="bar"
    )

    plt.title(
        "Model Performance Comparison"
    )

    plt.ylabel(
        "Score"
    )

    plt.ylim(
        0,
        1
    )

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            COMPARISON_DIR,
            "metrics_comparison.png"
        )
    )

    plt.close()



def main():

    create_label_distribution()

    create_wordcloud()

    create_model_comparison()

    print(
        "Visualization completed"
    )

    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":

    main()