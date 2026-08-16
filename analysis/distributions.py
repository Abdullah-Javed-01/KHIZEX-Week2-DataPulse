from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

from profiling.profiler import load_prepared_data


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = BASE_DIR / "reports" / "figures" / "distributions"
TABLES_DIR = BASE_DIR / "reports" / "tables"

DISTRIBUTION_TABLE = (
    TABLES_DIR / "distribution_analysis.csv"
)

TRANSFORMATION_TABLE = (
    TABLES_DIR / "transformation_comparison.csv"
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def safe_filename(name: str) -> str:
    """
    Convert column names into safe file names.
    """

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        name,
    ).strip("_")


def get_numeric_columns(
    df: pd.DataFrame,
) -> list[str]:

    return df.select_dtypes(
        include=np.number
    ).columns.tolist()


# ---------------------------------------------------------
# Distribution classification
# ---------------------------------------------------------

def count_kde_peaks(
    series: pd.Series,
) -> int:
    """
    Estimate the number of meaningful modes using KDE.
    """

    clean = series.dropna()

    if clean.nunique() < 5:
        return 1

    try:
        kde = gaussian_kde(clean)

        grid = np.linspace(
            clean.min(),
            clean.max(),
            300,
        )

        density = kde(grid)

        prominence = (
            density.max() * 0.10
        )

        peaks, _ = find_peaks(
            density,
            prominence=prominence,
        )

        return len(peaks)

    except Exception:
        return 1


def histogram_uniformity_score(
    series: pd.Series,
) -> float:
    """
    Measure how similar histogram bin counts are.

    Lower values indicate a more uniform distribution.
    """

    clean = series.dropna()

    counts, _ = np.histogram(
        clean,
        bins=10,
    )

    mean_count = counts.mean()

    if mean_count == 0:
        return np.inf

    return float(
        counts.std() / mean_count
    )


def classify_distribution(
    series: pd.Series,
) -> str:
    """
    Classify a numeric distribution into:
    approximately normal, right-skewed,
    left-skewed, bimodal, or uniform.
    """

    clean = series.dropna()

    if len(clean) < 10:
        return "insufficient data"

    skewness = clean.skew()
    kurtosis = clean.kurt()

    kde_peaks = count_kde_peaks(clean)

    uniformity = (
        histogram_uniformity_score(clean)
    )

    # Strong evidence of multiple modes
    if kde_peaks >= 2:
        return "bimodal/multimodal"

    # Near-flat histogram
    if (
        abs(skewness) < 0.25
        and kurtosis < -0.8
        and uniformity < 0.35
    ):
        return "approximately uniform"

    if skewness > 0.50:
        return "right-skewed"

    if skewness < -0.50:
        return "left-skewed"

    return "approximately normal/symmetric"


# ---------------------------------------------------------
# Distribution plots
# ---------------------------------------------------------

def plot_distribution(
    series: pd.Series,
    column: str,
    distribution_shape: str,
) -> None:

    clean = series.dropna()

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    sns.histplot(
        clean,
        kde=True,
        bins=30,
        ax=ax,
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    ax.set_xlabel(column)

    ax.set_ylabel("Frequency")

    caption = (
        f"{column} is classified as "
        f"{distribution_shape}; "
        f"skewness = {clean.skew():.2f}."
    )

    fig.text(
        0.5,
        0.01,
        caption,
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    filename = (
        FIGURES_DIR
        / f"{safe_filename(column)}_distribution.png"
    )

    fig.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Transformation analysis
# ---------------------------------------------------------

def apply_log_transformation(
    series: pd.Series,
) -> pd.Series:
    """
    Apply log1p transformation.

    Only valid when all observed values are >= 0.
    """

    clean = series.copy()

    return np.log1p(clean)


def plot_transformation_comparison(
    original: pd.Series,
    transformed: pd.Series,
    column: str,
    original_skew: float,
    transformed_skew: float,
) -> None:

    clean_original = original.dropna()
    clean_transformed = transformed.dropna()

    # Separate figures instead of subplots,
    # keeping each result easy to inspect.

    # Original
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    sns.histplot(
        clean_original,
        kde=True,
        bins=30,
        ax=ax,
    )

    ax.set_title(
        f"{column} — Original Distribution"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    fig.text(
        0.5,
        0.01,
        (
            f"Original distribution of {column}; "
            f"skewness = {original_skew:.2f}."
        ),
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    fig.savefig(
        FIGURES_DIR
        / (
            f"{safe_filename(column)}"
            "_transformation_original.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Transformed
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    sns.histplot(
        clean_transformed,
        kde=True,
        bins=30,
        ax=ax,
    )

    ax.set_title(
        f"{column} — Log1p Transformed Distribution"
    )

    ax.set_xlabel(
        f"log1p({column})"
    )

    ax.set_ylabel("Frequency")

    fig.text(
        0.5,
        0.01,
        (
            f"After log1p transformation, "
            f"skewness changed from "
            f"{original_skew:.2f} to "
            f"{transformed_skew:.2f}."
        ),
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    fig.savefig(
        FIGURES_DIR
        / (
            f"{safe_filename(column)}"
            "_transformation_log1p.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Full distribution analysis
# ---------------------------------------------------------

def analyze_distributions(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    numeric_columns = (
        get_numeric_columns(df)
    )

    for column in numeric_columns:

        series = df[column].dropna()

        skewness = float(
            series.skew()
        )

        kurtosis = float(
            series.kurt()
        )

        shape = classify_distribution(
            series
        )

        rows.append(
            {
                "column": column,
                "observed_count": len(series),
                "missing_count": int(
                    df[column].isna().sum()
                ),
                "skewness": round(
                    skewness,
                    4,
                ),
                "kurtosis": round(
                    kurtosis,
                    4,
                ),
                "distribution_shape": shape,
            }
        )

        print(
            f"{column:<18} "
            f"shape={shape:<28} "
            f"skew={skewness:>7.3f}"
        )

        plot_distribution(
            df[column],
            column,
            shape,
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Strong-skew transformation comparison
# ---------------------------------------------------------

def analyze_transformations(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    numeric_columns = (
        get_numeric_columns(df)
    )

    for column in numeric_columns:

        series = df[column]

        clean = series.dropna()

        if clean.empty:
            continue

        original_skew = float(
            clean.skew()
        )

        # Strong skew threshold
        if abs(original_skew) < 1.0:
            continue

        # log1p requires non-negative data
        if clean.min() < 0:
            rows.append(
                {
                    "column": column,
                    "transformation": "not applied",
                    "original_skewness": round(
                        original_skew,
                        4,
                    ),
                    "transformed_skewness": np.nan,
                    "absolute_skew_reduction": np.nan,
                    "improved_normality": "N/A",
                    "reason": (
                        "Contains negative values; "
                        "log1p unsuitable."
                    ),
                }
            )

            continue

        transformed = (
            apply_log_transformation(
                series
            )
        )

        transformed_skew = float(
            transformed.dropna().skew()
        )

        reduction = (
            abs(original_skew)
            - abs(transformed_skew)
        )

        improved = (
            abs(transformed_skew)
            < abs(original_skew)
        )

        rows.append(
            {
                "column": column,
                "transformation": "log1p",
                "original_skewness": round(
                    original_skew,
                    4,
                ),
                "transformed_skewness": round(
                    transformed_skew,
                    4,
                ),
                "absolute_skew_reduction": round(
                    reduction,
                    4,
                ),
                "improved_normality": (
                    "YES"
                    if improved
                    else "NO"
                ),
                "reason": (
                    "Applied because "
                    "|skewness| >= 1.0."
                ),
            }
        )

        plot_transformation_comparison(
            series,
            transformed,
            column,
            original_skew,
            transformed_skew,
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def run_distribution_analysis() -> None:

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_prepared_data()

    print("=" * 80)
    print(
        "DATAPULSE — DISTRIBUTION ANALYSIS"
    )
    print("=" * 80)

    print(
        "\nAnalyzing numeric distributions...\n"
    )

    distribution_results = (
        analyze_distributions(df)
    )

    distribution_results.to_csv(
        DISTRIBUTION_TABLE,
        index=False,
    )

    print(
        "\nStrong-skew transformation analysis...\n"
    )

    transformation_results = (
        analyze_transformations(df)
    )

    transformation_results.to_csv(
        TRANSFORMATION_TABLE,
        index=False,
    )

    print("\nTransformation results:")

    if transformation_results.empty:
        print(
            "No strongly skewed variables found."
        )
    else:
        print(
            transformation_results.to_string(
                index=False
            )
        )

    print("\nFiles generated:")
    print(
        f"  1. {DISTRIBUTION_TABLE}"
    )
    print(
        f"  2. {TRANSFORMATION_TABLE}"
    )
    print(
        f"  3. Distribution charts: {FIGURES_DIR}"
    )

    print(
        "\nDistribution analysis complete."
    )

    print("=" * 80)


if __name__ == "__main__":
    run_distribution_analysis()