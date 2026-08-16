from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "AirQualityUCI.csv"
PROCESSED_DATA_PATH = (
    BASE_DIR / "data" / "processed" / "air_quality_prepared.csv"
)


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

def load_raw_data() -> pd.DataFrame:
    """
    Load the original UCI Air Quality CSV.

    Important dataset formatting:
    - Semicolon-separated values
    - Decimal comma notation
    - -200 represents missing sensor measurements
    """

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at:\n{RAW_DATA_PATH}"
        )

    df = pd.read_csv(
        RAW_DATA_PATH,
        sep=";",
        decimal=",",
    )

    return df


# ---------------------------------------------------------
# Structural cleanup
# ---------------------------------------------------------

def remove_empty_structure(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """
    Remove completely empty trailing rows and columns.

    These are CSV formatting artefacts rather than observations.
    """

    original_rows, original_cols = df.shape

    # Remove completely empty columns
    df = df.dropna(axis=1, how="all")

    # Remove completely empty rows
    df = df.dropna(axis=0, how="all").reset_index(drop=True)

    removed_rows = original_rows - len(df)
    removed_cols = original_cols - df.shape[1]

    return df, removed_rows, removed_cols


# ---------------------------------------------------------
# Missing values
# ---------------------------------------------------------

def replace_missing_sentinel(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Convert the dataset's -200 missing-value marker to NaN.
    """

    numeric_cols = df.select_dtypes(include=np.number).columns

    sentinel_counts = (df[numeric_cols] == -200).sum()

    df[numeric_cols] = df[numeric_cols].replace(-200, np.nan)

    return df, sentinel_counts


# ---------------------------------------------------------
# Temporal features
# ---------------------------------------------------------

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse Date and Time and create useful temporal/categorical features.
    """

    time_clean = (
        df["Time"]
        .astype(str)
        .str.replace(".", ":", regex=False)
    )

    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + time_clean,
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    # Numeric temporal feature
    df["hour"] = df["datetime"].dt.hour

    # Categorical temporal features
    df["day_of_week"] = (
        df["datetime"]
        .dt.day_name()
        .astype("category")
    )

    df["month_name"] = (
        df["datetime"]
        .dt.month_name()
        .astype("category")
    )

    season_map = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    }

    df["season"] = (
        df["datetime"]
        .dt.month
        .map(season_map)
        .astype("category")
    )

    df["time_of_day"] = pd.cut(
        df["hour"],
        bins=[0, 6, 12, 18, 24],
        labels=[
            "Night",
            "Morning",
            "Afternoon",
            "Evening",
        ],
        right=False,
        include_lowest=True,
    ).astype("category")

    df["is_weekend"] = (
        df["datetime"]
        .dt.dayofweek
        .ge(5)
        .map(
            {
                True: "Weekend",
                False: "Weekday",
            }
        )
        .astype("category")
    )

    return df


# ---------------------------------------------------------
# Missing-value summary
# ---------------------------------------------------------

def create_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce missing-value counts and percentages.
    """

    summary = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_percentage": (
                df.isna().mean() * 100
            ).round(2),
        }
    )

    return summary.sort_values(
        "missing_percentage",
        ascending=False,
    )


# ---------------------------------------------------------
# Main preparation function
# ---------------------------------------------------------

def prepare_data(
    save_processed: bool = True,
) -> pd.DataFrame:
    """
    Run initial structural preparation.

    No imputation or outlier removal is performed here.
    """

    raw_df = load_raw_data()

    original_shape = raw_df.shape

    df, removed_rows, removed_cols = remove_empty_structure(
        raw_df
    )

    df, sentinel_counts = replace_missing_sentinel(df)

    df = create_time_features(df)

    missing_summary = create_missing_summary(df)

    duplicate_count = df.duplicated().sum()

    print("=" * 65)
    print("DATAPULSE — INITIAL DATA VALIDATION")
    print("=" * 65)

    print(f"\nOriginal CSV shape : {original_shape}")
    print(
        f"Empty rows removed : {removed_rows}"
    )
    print(
        f"Empty columns removed : {removed_cols}"
    )

    print(
        f"Prepared dataset shape : {df.shape}"
    )

    print(
        f"Duplicate rows : {duplicate_count}"
    )

    print(
        f"Invalid datetime values : "
        f"{df['datetime'].isna().sum()}"
    )

    print("\nMissing-value sentinel (-200) counts:")
    print(
        sentinel_counts[
            sentinel_counts > 0
        ].sort_values(
            ascending=False
        )
    )

    print("\nMissing-value summary:")
    print(missing_summary)

    print("\nColumns exceeding 20% missingness:")

    high_missing = missing_summary[
        missing_summary["missing_percentage"] > 20
    ]

    if high_missing.empty:
        print("None")
    else:
        print(high_missing)

    if save_processed:
        PROCESSED_DATA_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        df.to_csv(
            PROCESSED_DATA_PATH,
            index=False,
        )

        print(
            "\nPrepared dataset saved to:"
        )
        print(PROCESSED_DATA_PATH)

    print("\nInitial validation complete.")
    print("=" * 65)

    return df


if __name__ == "__main__":
    prepare_data()