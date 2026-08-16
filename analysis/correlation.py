from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from profiling.profiler import load_prepared_data


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = BASE_DIR / "reports" / "figures"
TABLES_DIR = BASE_DIR / "reports" / "tables"

HEATMAP_PATH = FIGURES_DIR / "correlation_heatmap.png"

MATRIX_PATH = TABLES_DIR / "correlation_matrix.csv"

HIGH_CORRELATION_PATH = (
    TABLES_DIR / "high_correlation_pairs.csv"
)


# ---------------------------------------------------------
# Numeric dataset
# ---------------------------------------------------------

def get_numeric_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return all numeric variables used for correlation analysis.
    """

    return df.select_dtypes(
        include=np.number
    ).copy()


# ---------------------------------------------------------
# Correlation matrix
# ---------------------------------------------------------

def calculate_correlation_matrix(
    numeric_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate Pearson correlation coefficients.

    Pandas uses pairwise complete observations,
    so rows missing one of the two variables are
    excluded only for that particular correlation.
    """

    return numeric_df.corr(
        method="pearson"
    )


# ---------------------------------------------------------
# High-correlation extraction
# ---------------------------------------------------------

def extract_high_correlations(
    numeric_df: pd.DataFrame,
    correlation_matrix: pd.DataFrame,
    threshold: float = 0.70,
) -> pd.DataFrame:
    """
    Extract unique feature pairs whose absolute
    Pearson correlation exceeds the threshold.
    """

    rows = []

    columns = correlation_matrix.columns

    total_rows = len(numeric_df)

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            feature_1 = columns[i]
            feature_2 = columns[j]

            correlation = correlation_matrix.loc[
                feature_1,
                feature_2,
            ]

            if pd.isna(correlation):
                continue

            if abs(correlation) <= threshold:
                continue

            # Number of observations where both
            # variables are available.
            pairwise_count = (
                numeric_df[
                    [feature_1, feature_2]
                ]
                .dropna()
                .shape[0]
            )

            pairwise_percentage = (
                pairwise_count
                / total_rows
                * 100
            )

            direction = (
                "positive"
                if correlation > 0
                else "negative"
            )

            strength = (
                "very strong"
                if abs(correlation) >= 0.90
                else "strong"
            )

            # Sparse pairs need greater caution.
            if pairwise_percentage < 50:
                reliability_note = (
                    "CAUTION: correlation is based "
                    "on less than 50% of the dataset."
                )
            elif pairwise_percentage < 80:
                reliability_note = (
                    "Moderate missing-data caution."
                )
            else:
                reliability_note = (
                    "Based on most available records."
                )

            rows.append(
                {
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation_r": round(
                        correlation,
                        4,
                    ),
                    "absolute_r": round(
                        abs(correlation),
                        4,
                    ),
                    "direction": direction,
                    "strength": strength,
                    "pairwise_observations": (
                        pairwise_count
                    ),
                    "pairwise_percentage": round(
                        pairwise_percentage,
                        2,
                    ),
                    "reliability_note": (
                        reliability_note
                    ),
                }
            )

    result = pd.DataFrame(rows)

    if not result.empty:

        result = result.sort_values(
            "absolute_r",
            ascending=False,
        ).reset_index(drop=True)

    return result


# ---------------------------------------------------------
# Heatmap
# ---------------------------------------------------------

def plot_correlation_heatmap(
    correlation_matrix: pd.DataFrame,
) -> None:
    """
    Create and save the numeric correlation heatmap.
    """

    fig, ax = plt.subplots(
        figsize=(14, 11)
    )

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        square=True,
        ax=ax,
    )

    ax.set_title(
        "Pearson Correlation Heatmap — "
        "UCI Air Quality Dataset",
        pad=18,
    )

    ax.set_xlabel("Numeric Features")
    ax.set_ylabel("Numeric Features")

    fig.text(
        0.5,
        0.01,
        (
            "Pearson r ranges from -1 to +1; "
            "larger absolute values indicate "
            "stronger linear relationships."
        ),
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.035, 1, 1]
    )

    fig.savefig(
        HEATMAP_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Console output
# ---------------------------------------------------------

def print_high_correlations(
    high_correlations: pd.DataFrame,
) -> None:

    print(
        "\nFeature pairs with |r| > 0.70:"
    )

    if high_correlations.empty:

        print(
            "No feature pairs exceeded the threshold."
        )

        return

    display_columns = [
        "feature_1",
        "feature_2",
        "correlation_r",
        "pairwise_observations",
        "pairwise_percentage",
    ]

    print(
        high_correlations[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nNumber of high-correlation pairs:",
        len(high_correlations),
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def run_correlation_analysis() -> None:

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_prepared_data()

    numeric_df = get_numeric_data(df)

    print("=" * 85)
    print(
        "DATAPULSE — CORRELATION ANALYSIS"
    )
    print("=" * 85)

    print(
        f"\nNumeric variables analyzed: "
        f"{numeric_df.shape[1]}"
    )

    correlation_matrix = (
        calculate_correlation_matrix(
            numeric_df
        )
    )

    high_correlations = (
        extract_high_correlations(
            numeric_df,
            correlation_matrix,
            threshold=0.70,
        )
    )

    correlation_matrix.to_csv(
        MATRIX_PATH
    )

    high_correlations.to_csv(
        HIGH_CORRELATION_PATH,
        index=False,
    )

    plot_correlation_heatmap(
        correlation_matrix
    )

    print_high_correlations(
        high_correlations
    )

    print("\nFiles generated:")
    print(
        f"  1. {HEATMAP_PATH}"
    )
    print(
        f"  2. {MATRIX_PATH}"
    )
    print(
        f"  3. {HIGH_CORRELATION_PATH}"
    )

    print(
        "\nCorrelation analysis complete."
    )

    print("=" * 85)


if __name__ == "__main__":
    run_correlation_analysis()