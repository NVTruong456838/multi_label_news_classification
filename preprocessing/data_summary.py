import os
import ast

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "multilabel_dataset.csv"
)

OUTPUT_CSV = os.path.join(
    PROJECT_ROOT,
    "data",
    "final",
    "dataset_summary.csv"
)

OUTPUT_PLOT = os.path.join(
    PROJECT_ROOT,
    "visualization",
    "dataset_label_distribution.png"
)


def load_dataset():

    return pd.read_csv(
        INPUT_FILE
    )


def parse_labels(df):

    df["labels"] = df[
        "labels"
    ].apply(
        ast.literal_eval
    )

    return df


def calculate_statistics(df):

    total_samples = len(df)

    label_counts = {}

    total_labels = 0

    for labels in df["labels"]:

        total_labels += len(
            labels
        )

        for label in labels:

            label_counts[label] = (

                label_counts.get(
                    label,
                    0
                ) + 1

            )

    avg_labels = (
        total_labels
        /
        total_samples
    )

    return {

        "total_samples":
            total_samples,

        "total_labels":
            total_labels,

        "avg_labels_per_sample":
            round(
                avg_labels,
                2
            )

    }, label_counts


def save_summary(
    stats,
    label_counts
):

    rows = []

    rows.append({

        "metric":
            "total_samples",

        "value":
            stats[
                "total_samples"
            ]
    })

    rows.append({

        "metric":
            "total_labels",

        "value":
            stats[
                "total_labels"
            ]
    })

    rows.append({

        "metric":
            "avg_labels_per_sample",

        "value":
            stats[
                "avg_labels_per_sample"
            ]
    })

    for label, count in (
        label_counts.items()
    ):

        rows.append({

            "metric":
                label,

            "value":
                count
        })

    pd.DataFrame(
        rows
    ).to_csv(

        OUTPUT_CSV,

        index=False,

        encoding="utf-8-sig"
    )


def plot_distribution(
    label_counts
):

    os.makedirs(
        os.path.dirname(
            OUTPUT_PLOT
        ),
        exist_ok=True
    )

    labels = list(
        label_counts.keys()
    )

    counts = list(
        label_counts.values()
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.bar(
        labels,
        counts
    )

    plt.title(
        "Label Distribution"
    )

    plt.xlabel(
        "Labels"
    )

    plt.ylabel(
        "Count"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PLOT
    )

    plt.close()


def main():

    print("=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)

    df = load_dataset()

    df = parse_labels(
        df
    )

    stats, label_counts = (
        calculate_statistics(
            df
        )
    )

    print()

    print(
        f"Samples: {stats['total_samples']}"
    )

    print(
        f"Total Labels: {stats['total_labels']}"
    )

    print(
        f"Avg Labels/Sample: {stats['avg_labels_per_sample']}"
    )

    print()

    for label, count in (
        sorted(
            label_counts.items()
        )
    ):

        print(
            f"{label:<15} {count}"
        )

    save_summary(
        stats,
        label_counts
    )

    plot_distribution(
        label_counts
    )

    print()

    print(
        f"Saved: {OUTPUT_CSV}"
    )

    print(
        f"Saved: {OUTPUT_PLOT}"
    )


if __name__ == "__main__":

    main()