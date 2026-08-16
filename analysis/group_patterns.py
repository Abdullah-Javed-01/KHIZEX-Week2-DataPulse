import numpy as np
import pandas as pd

from profiling.profiler import load_prepared_data


def print_group_summary(
    df: pd.DataFrame,
    value_column: str,
    group_column: str,
) -> None:

    summary = (
        df.groupby(
            group_column,
            observed=True,
        )[value_column]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
        )
        .round(4)
    )

    print(
        f"\n{value_column} grouped by {group_column}"
    )

    print("-" * 65)

    print(
        summary.to_string()
    )


def run_group_pattern_analysis() -> None:

    df = load_prepared_data()

    print("=" * 80)
    print(
        "DATAPULSE — GROUP PATTERN EXPLORATION"
    )
    print("=" * 80)

    # Traffic-related pollutant patterns
    print_group_summary(
        df,
        "CO(GT)",
        "is_weekend",
    )

    print_group_summary(
        df,
        "NOx(GT)",
        "is_weekend",
    )

    # Time-of-day patterns
    print_group_summary(
        df,
        "CO(GT)",
        "time_of_day",
    )

    print_group_summary(
        df,
        "NOx(GT)",
        "time_of_day",
    )

    # Seasonal patterns
    print_group_summary(
        df,
        "CO(GT)",
        "season",
    )

    print_group_summary(
        df,
        "NOx(GT)",
        "season",
    )

    print_group_summary(
        df,
        "T",
        "season",
    )

    print_group_summary(
        df,
        "RH",
        "season",
    )

    print("\nPattern exploration complete.")
    print("=" * 80)


if __name__ == "__main__":
    run_group_pattern_analysis()