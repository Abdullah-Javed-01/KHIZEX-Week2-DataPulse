from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from data.data_loader import (
    create_time_features,
    load_raw_data,
    remove_empty_structure,
    replace_missing_sentinel,
)


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TABLES_DIR = BASE_DIR / "reports" / "tables"

PROFILE_OUTPUT = TABLES_DIR / "column_profile.csv"

CATEGORICAL_OUTPUT = (
    TABLES_DIR / "categorical_top10_frequencies.csv"
)


# ---------------------------------------------------------
# Load prepared in-memory dataset
# ---------------------------------------------------------

def load_prepared_data() -> pd.DataFrame:
    """
    Load and prepare the dataset without performing
    imputation or outlier removal.
    """

    df = load_raw_data()

    df, _, _ = remove_empty_structure(df)

    df, _ = replace_missing_sentinel(df)

    df = create_time_features(df)

    return df


# ---------------------------------------------------------
# Logical data type
# ---------------------------------------------------------

def infer_column_type(series: pd.Series) -> str:
    """
    Infer a stakeholder-friendly logical data type.
    """

    if is_datetime64_any_dtype(series):
        return "datetime"

    if isinstance(
        series.dtype,
        pd.CategoricalDtype,
    ):
        return "categorical"

    if is_numeric_dtype(series):

        non_missing = series.dropna()

        if non_missing.empty:
            return "numeric"

        # Detect integer-like numeric variables even when
        # stored as float because NaN forces float dtype.
        integer_like = np.all(
            np.isclose(
                non_missing,
                np.round(non_missing),
            )
        )

        if integer_like:
            return "numeric_integer/count"

        return "numeric_continuous"

    return "categorical/text"


# ---------------------------------------------------------
# Main column profile
# ---------------------------------------------------------

def create_column_profile(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a profiling table for every column.

    Numeric variables include:
    mean, median, standard deviation, min, max,
    skewness, and kurtosis.
    """

    rows = []

    total_rows = len(df)

    for column in df.columns:

        series = df[column]

        missing_count = int(series.isna().sum())

        missing_percentage = (
            missing_count / total_rows * 100
        )

        logical_type = infer_column_type(series)

        row = {
            "column": column,
            "pandas_dtype": str(series.dtype),
            "logical_type": logical_type,
            "cardinality": int(
                series.nunique(dropna=True)
            ),
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_percentage,
                2,
            ),
            "high_missing_flag": (
                "YES"
                if missing_percentage > 20
                else "NO"
            ),
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
        }

        if is_numeric_dtype(series):

            numeric_series = series.dropna()

            if not numeric_series.empty:

                row.update(
                    {
                        "mean": numeric_series.mean(),
                        "median": numeric_series.median(),
                        "std": numeric_series.std(),
                        "min": numeric_series.min(),
                        "max": numeric_series.max(),
                        "skewness": numeric_series.skew(),
                        "kurtosis": numeric_series.kurt(),
                    }
                )

        rows.append(row)

    profile = pd.DataFrame(rows)

    numeric_stat_columns = [
        "mean",
        "median",
        "std",
        "min",
        "max",
        "skewness",
        "kurtosis",
    ]

    profile[numeric_stat_columns] = (
        profile[numeric_stat_columns]
        .round(4)
    )

    return profile


# ---------------------------------------------------------
# Categorical frequency tables
# ---------------------------------------------------------

def create_categorical_frequencies(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce top-10 frequency tables for every
    categorical/text column.
    """

    frequency_rows = []

    for column in df.columns:

        logical_type = infer_column_type(df[column])

        if logical_type not in {
            "categorical",
            "categorical/text",
        }:
            continue

        series = df[column].dropna()

        if series.empty:
            continue

        counts = (
            series
            .astype(str)
            .value_counts()
            .head(10)
        )

        total_non_missing = len(series)

        for rank, (value, count) in enumerate(
            counts.items(),
            start=1,
        ):

            percentage = (
                count / total_non_missing * 100
            )

            frequency_rows.append(
                {
                    "column": column,
                    "rank": rank,
                    "value": value,
                    "count": int(count),
                    "percentage": round(
                        percentage,
                        2,
                    ),
                }
            )

    return pd.DataFrame(frequency_rows)


# ---------------------------------------------------------
# Console summaries
# ---------------------------------------------------------

def print_dataset_summary(
    df: pd.DataFrame,
    profile: pd.DataFrame,
) -> None:

    print("=" * 75)
    print("DATAPULSE — COLUMN PROFILING")
    print("=" * 75)

    print(
        f"\nDataset dimensions : "
        f"{df.shape[0]} rows x {df.shape[1]} columns"
    )

    print("\nLogical data-type counts:")
    print(
        profile["logical_type"]
        .value_counts()
        .to_string()
    )

    print("\nMissing-value profile:")

    missing_view = profile[
        [
            "column",
            "missing_count",
            "missing_percentage",
            "high_missing_flag",
        ]
    ].sort_values(
        "missing_percentage",
        ascending=False,
    )

    print(
        missing_view.to_string(
            index=False
        )
    )

    print("\nColumns requiring >20% missingness decision:")

    high_missing = profile[
        profile["high_missing_flag"] == "YES"
    ][
        [
            "column",
            "missing_count",
            "missing_percentage",
        ]
    ]

    if high_missing.empty:
        print("None")
    else:
        print(
            high_missing.to_string(
                index=False
            )
        )

    print("\nNumeric descriptive statistics:")

    numeric_profile = profile[
        profile["logical_type"].str.startswith(
            "numeric"
        )
    ][
        [
            "column",
            "mean",
            "median",
            "std",
            "min",
            "max",
            "skewness",
            "kurtosis",
        ]
    ]

    print(
        numeric_profile.to_string(
            index=False
        )
    )


# ---------------------------------------------------------
# Run complete profiling stage
# ---------------------------------------------------------

def run_profiling() -> None:

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_prepared_data()

    profile = create_column_profile(df)

    categorical_frequencies = (
        create_categorical_frequencies(df)
    )

    profile.to_csv(
        PROFILE_OUTPUT,
        index=False,
    )

    categorical_frequencies.to_csv(
        CATEGORICAL_OUTPUT,
        index=False,
    )

    print_dataset_summary(
        df,
        profile,
    )

    print("\nFiles generated:")

    print(
        f"  1. {PROFILE_OUTPUT}"
    )

    print(
        f"  2. {CATEGORICAL_OUTPUT}"
    )

    print("\nColumn profiling complete.")

    print("=" * 75)


if __name__ == "__main__":
    run_profiling()