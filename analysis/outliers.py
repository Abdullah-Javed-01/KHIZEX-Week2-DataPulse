from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import zscore

from profiling.profiler import load_prepared_data


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = (
    BASE_DIR
    / "reports"
    / "figures"
    / "outliers"
)

TABLES_DIR = (
    BASE_DIR
    / "reports"
    / "tables"
)

OUTLIER_TABLE = (
    TABLES_DIR
    / "outlier_analysis.csv"
)


# ---------------------------------------------------------
# Known strongly skewed variables
# ---------------------------------------------------------

TRANSFORM_COLUMNS = {
    "CO(GT)",
    "NMHC(GT)",
    "C6H6(GT)",
    "NOx(GT)",
    "PT08.S3(NOx)",
}


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def safe_filename(name: str) -> str:
    """
    Convert a column name into a safe file name.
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
# IQR detection
# ---------------------------------------------------------

def detect_iqr_outliers(
    series: pd.Series,
) -> dict:
    """
    Detect outliers using the 1.5 x IQR rule.
    """

    clean = series.dropna()

    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    mask = (
        (clean < lower_fence)
        | (clean > upper_fence)
    )

    indices = set(
        clean.index[mask].tolist()
    )

    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "count": len(indices),
        "indices": indices,
    }


# ---------------------------------------------------------
# Z-score detection
# ---------------------------------------------------------

def detect_zscore_outliers(
    series: pd.Series,
) -> dict:
    """
    Detect outliers using |z| > 3.
    """

    clean = series.dropna()

    if clean.empty:
        return {
            "count": 0,
            "indices": set(),
        }

    if clean.std() == 0:
        return {
            "count": 0,
            "indices": set(),
        }

    z_scores = np.abs(
        zscore(
            clean,
            nan_policy="omit",
        )
    )

    mask = z_scores > 3

    indices = set(
        clean.index[mask].tolist()
    )

    return {
        "count": len(indices),
        "indices": indices,
    }


# ---------------------------------------------------------
# Handling decision
# ---------------------------------------------------------

def choose_outlier_decision(
    column: str,
) -> tuple[str, str]:
    """
    Provide an explicit handling decision for
    each numeric feature.
    """

    if column in TRANSFORM_COLUMNS:

        return (
            "TRANSFORM",
            (
                "Observed extremes are consistent with "
                "strong right-skewness. Retain the raw "
                "observations and use log1p transformation "
                "when a more symmetric distribution is "
                "required; do not delete valid pollution "
                "or sensor events."
            ),
        )

    if column == "hour":

        return (
            "RETAIN",
            (
                "Hour is naturally bounded from 0 to 23. "
                "Values within this range are valid temporal "
                "observations rather than anomalous readings."
            ),
        )

    if column in {
        "T",
        "RH",
        "AH",
    }:

        return (
            "RETAIN",
            (
                "Extreme values remain within the observed "
                "environmental measurement range. There is "
                "no evidence that they are data-entry errors, "
                "so they are retained."
            ),
        )

    return (
        "RETAIN",
        (
            "Extreme sensor or pollutant readings may "
            "represent genuine environmental events. "
            "Without evidence of measurement error, "
            "removal or capping could destroy meaningful "
            "variation, so the observations are retained."
        ),
    )


# ---------------------------------------------------------
# Outlier analysis
# ---------------------------------------------------------

def analyze_outliers(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    numeric_columns = (
        get_numeric_columns(df)
    )

    for column in numeric_columns:

        series = df[column]

        clean_count = int(
            series.notna().sum()
        )

        iqr_result = (
            detect_iqr_outliers(
                series
            )
        )

        z_result = (
            detect_zscore_outliers(
                series
            )
        )

        overlap = (
            iqr_result["indices"]
            & z_result["indices"]
        )

        decision, rationale = (
            choose_outlier_decision(
                column
            )
        )

        iqr_percentage = (
            iqr_result["count"]
            / clean_count
            * 100
            if clean_count
            else 0
        )

        z_percentage = (
            z_result["count"]
            / clean_count
            * 100
            if clean_count
            else 0
        )

        rows.append(
            {
                "column": column,
                "observed_count": clean_count,

                "q1": round(
                    iqr_result["q1"],
                    4,
                ),

                "q3": round(
                    iqr_result["q3"],
                    4,
                ),

                "iqr": round(
                    iqr_result["iqr"],
                    4,
                ),

                "lower_fence": round(
                    iqr_result[
                        "lower_fence"
                    ],
                    4,
                ),

                "upper_fence": round(
                    iqr_result[
                        "upper_fence"
                    ],
                    4,
                ),

                "iqr_outliers": (
                    iqr_result["count"]
                ),

                "iqr_outlier_percentage": round(
                    iqr_percentage,
                    2,
                ),

                "zscore_outliers": (
                    z_result["count"]
                ),

                "zscore_outlier_percentage": round(
                    z_percentage,
                    2,
                ),

                "method_overlap": len(
                    overlap
                ),

                "decision": decision,

                "rationale": rationale,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Box plots
# ---------------------------------------------------------

def create_boxplots(
    df: pd.DataFrame,
) -> None:

    numeric_columns = (
        get_numeric_columns(df)
    )

    for column in numeric_columns:

        clean = (
            df[column]
            .dropna()
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        sns.boxplot(
            x=clean,
            ax=ax,
        )

        ax.set_title(
            f"Outlier Inspection — {column}"
        )

        ax.set_xlabel(column)

        ax.set_ylabel("")

        fig.text(
            0.5,
            0.01,
            (
                f"Box plot for {column}; "
                "points beyond the whiskers are "
                "potential IQR-defined outliers."
            ),
            ha="center",
            fontsize=9,
        )

        fig.tight_layout(
            rect=[0, 0.05, 1, 1]
        )

        path = (
            FIGURES_DIR
            / (
                f"{safe_filename(column)}"
                "_boxplot.png"
            )
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ---------------------------------------------------------
# Console report
# ---------------------------------------------------------

def print_results(
    results: pd.DataFrame,
) -> None:

    display_columns = [
        "column",
        "observed_count",
        "iqr_outliers",
        "iqr_outlier_percentage",
        "zscore_outliers",
        "zscore_outlier_percentage",
        "method_overlap",
        "decision",
    ]

    print(
        results[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nHandling decision counts:"
    )

    print(
        results[
            "decision"
        ]
        .value_counts()
        .to_string()
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def run_outlier_analysis() -> None:

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_prepared_data()

    print("=" * 95)
    print(
        "DATAPULSE — OUTLIER DETECTION & HANDLING"
    )
    print("=" * 95)

    print(
        "\nApplying IQR and Z-score methods...\n"
    )

    results = analyze_outliers(
        df
    )

    results.to_csv(
        OUTLIER_TABLE,
        index=False,
    )

    create_boxplots(
        df
    )

    print_results(
        results
    )

    print(
        "\nImportant:"
    )

    print(
        "No rows were silently removed or capped."
    )

    print(
        "All detected outlier groups have an "
        "explicit documented handling decision."
    )

    print("\nFiles generated:")

    print(
        f"  1. {OUTLIER_TABLE}"
    )

    print(
        f"  2. Box plots: {FIGURES_DIR}"
    )

    print(
        "\nOutlier analysis complete."
    )

    print("=" * 95)


if __name__ == "__main__":
    run_outlier_analysis()