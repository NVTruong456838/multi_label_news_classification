import os
import pandas as pd

import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

BILSTM_RESULT = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "bilstm",
    "bilstm_test_results.csv"
)

BIGRU_RESULT = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "bigru",
    "bigru_test_results.csv"
)

PHOBERT_RESULT = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "phobert",
    "phobert_test_results.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "evaluation",
    "comparison"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "model_comparison.csv"
)

OUTPUT_FIG = os.path.join(
    OUTPUT_DIR,
    "metrics_comparison.png"
)

print("=" * 60)
print("LOADING RESULTS")
print("=" * 60)

bilstm = pd.read_csv(
    BILSTM_RESULT
)

bigru = pd.read_csv(
    BIGRU_RESULT
)

phobert = pd.read_csv(
    PHOBERT_RESULT
)

comparison = pd.DataFrame([

    {
        "model": "BiLSTM",
        **bilstm.iloc[0].to_dict()
    },

    {
        "model": "BiGRU",
        **bigru.iloc[0].to_dict()
    },

    {
        "model": "PhoBERT",
        **phobert.iloc[0].to_dict()
    }

])

comparison.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nComparison Table")

print(comparison)

metrics = [

    "accuracy",
    "precision",
    "recall",
    "micro_f1",
    "macro_f1"
]

comparison_plot = comparison[
    ["model"] + metrics
]

comparison_plot.set_index(
    "model"
).plot(
    kind="bar",
    figsize=(10, 6)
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
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    OUTPUT_FIG
)

plt.close()

print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_FIG)