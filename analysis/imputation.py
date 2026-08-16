from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.stats import ks_2samp

from sklearn.impute import KNNImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

from profiling.profiler import load_prepared_data


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

TARGET = "CO(GT)"

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = (
    BASE_DIR
    / "reports"
    / "figures"
    / "imputation"
)

TABLES_DIR = (
    BASE_DIR
    / "reports"
    / "tables"
)

COMPARISON_TABLE = (
    TABLES_DIR
    / "imputation_comparison.csv"
)

VALIDATION_TABLE = (
    TABLES_DIR
    / "imputation_validation.csv"
)


# ---------------------------------------------------------
# Helper
# ---------------------------------------------------------

def safe_filename(name: str) -> str:

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        name,
    ).strip("_")


# ---------------------------------------------------------
# Median imputation
# ---------------------------------------------------------

def median_imputation(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Fill missing CO(GT) values using the median.

    Median is preferred over mean because CO(GT)
    is strongly right-skewed.
    """

    series = df[TARGET].copy()

    median_value = (
        series.median()
    )

    return series.fillna(
        median_value
    )


# ---------------------------------------------------------
# Forward-fill imputation
# ---------------------------------------------------------

def forward_fill_imputation(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Fill CO(GT) using temporal ordering.

    Since observations are hourly, the previous
    measurement provides a meaningful time-aware
    estimate.

    Back-fill is used only if an initial leading
    gap cannot be filled by forward-fill.
    """

    ordered = (
        df[
            ["datetime", TARGET]
        ]
        .sort_values("datetime")
        .copy()
    )

    filled = (
        ordered[TARGET]
        .ffill()
    )

    # Safety fallback for leading missing values
    # only if forward-fill cannot fill them.
    if filled.isna().any():

        filled = filled.bfill()

    filled.index = ordered.index

    return filled.reindex(
        df.index
    )


# ---------------------------------------------------------
# KNN imputation
# ---------------------------------------------------------

def knn_imputation(
    df: pd.DataFrame,
    n_neighbors: int = 5,
) -> pd.Series:
    """
    Impute CO(GT) using standardized numeric
    predictors and KNNImputer.

    Features with >20% missingness are excluded
    from the predictor set.
    """

    numeric_df = (
        df.select_dtypes(
            include=np.number
        )
        .copy()
    )

    missing_percentage = (
        numeric_df.isna().mean()
        * 100
    )

    predictors = [
        column
        for column in numeric_df.columns
        if (
            column != TARGET
            and missing_percentage[column] <= 20
            and numeric_df[column].nunique(
                dropna=True
            ) > 1
        )
    ]

    columns = [
        TARGET,
        *predictors,
    ]

    matrix = (
        numeric_df[
            columns
        ]
        .copy()
    )

    # Scaling is important because KNN distance
    # would otherwise be dominated by variables
    # measured on larger numeric scales.
    scaler = StandardScaler()

    scaled_matrix = (
        scaler.fit_transform(
            matrix
        )
    )

    imputer = KNNImputer(
        n_neighbors=n_neighbors,
        weights="distance",
    )

    imputed_scaled = (
        imputer.fit_transform(
            scaled_matrix
        )
    )

    imputed_matrix = (
        scaler.inverse_transform(
            imputed_scaled
        )
    )

    result = pd.Series(
        imputed_matrix[:, 0],
        index=df.index,
        name=TARGET,
    )

    # Preserve every originally observed value
    # exactly.
    observed_mask = (
        df[TARGET].notna()
    )

    result.loc[
        observed_mask
    ] = df.loc[
        observed_mask,
        TARGET,
    ]

    return result


# ---------------------------------------------------------
# Generate all strategies
# ---------------------------------------------------------

def generate_imputations(
    df: pd.DataFrame,
) -> dict[str, pd.Series]:

    return {
        "Median": (
            median_imputation(df)
        ),

        "Forward Fill": (
            forward_fill_imputation(df)
        ),

        "KNN": (
            knn_imputation(
                df,
                n_neighbors=5,
            )
        ),
    }


# ---------------------------------------------------------
# Distribution comparison
# ---------------------------------------------------------

def compare_distributions(
    df: pd.DataFrame,
    strategies: dict,
) -> pd.DataFrame:
    """
    Compare the observed CO distribution with
    values generated specifically for missing rows.
    """

    observed = (
        df[TARGET]
        .dropna()
    )

    missing_mask = (
        df[TARGET].isna()
    )

    rows = []

    for strategy_name, completed in strategies.items():

        imputed_only = (
            completed[
                missing_mask
            ]
            .dropna()
        )

        ks_result = (
            ks_2samp(
                observed,
                imputed_only,
            )
        )

        rows.append(
            {
                "strategy": strategy_name,

                "missing_values_filled": (
                    len(imputed_only)
                ),

                "observed_mean": round(
                    observed.mean(),
                    4,
                ),

                "imputed_mean": round(
                    imputed_only.mean(),
                    4,
                ),

                "observed_median": round(
                    observed.median(),
                    4,
                ),

                "imputed_median": round(
                    imputed_only.median(),
                    4,
                ),

                "observed_std": round(
                    observed.std(),
                    4,
                ),

                "imputed_std": round(
                    imputed_only.std(),
                    4,
                ),

                "observed_skewness": round(
                    observed.skew(),
                    4,
                ),

                "imputed_skewness": round(
                    imputed_only.skew(),
                    4,
                ),

                "ks_statistic": round(
                    ks_result.statistic,
                    4,
                ),

                "ks_p_value": round(
                    ks_result.pvalue,
                    6,
                ),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Overlay histograms
# ---------------------------------------------------------

def create_imputation_plots(
    df: pd.DataFrame,
    strategies: dict,
) -> None:

    observed = (
        df[TARGET]
        .dropna()
    )

    missing_mask = (
        df[TARGET].isna()
    )

    for strategy_name, completed in strategies.items():

        imputed_only = (
            completed[
                missing_mask
            ]
            .dropna()
        )

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        sns.histplot(
            observed,
            bins=30,
            stat="density",
            alpha=0.45,
            label="Observed CO(GT)",
            ax=ax,
        )

        sns.histplot(
            imputed_only,
            bins=30,
            stat="density",
            alpha=0.45,
            label=f"{strategy_name} imputed values",
            ax=ax,
        )

        ax.set_title(
            f"CO(GT) Imputation Comparison — "
            f"{strategy_name}"
        )

        ax.set_xlabel(
            "CO(GT)"
        )

        ax.set_ylabel(
            "Density"
        )

        ax.legend()

        fig.text(
            0.5,
            0.01,
            (
                f"Observed CO(GT) distribution "
                f"compared with values produced by "
                f"{strategy_name} imputation."
            ),
            ha="center",
            fontsize=9,
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 1]
        )

        filename = (
            FIGURES_DIR
            / (
                f"{safe_filename(TARGET)}_"
                f"{safe_filename(strategy_name)}_"
                "comparison.png"
            )
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ---------------------------------------------------------
# Artificial holdout validation
# ---------------------------------------------------------

def validate_imputation_methods(
    df: pd.DataFrame,
    holdout_fraction: float = 0.10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Temporarily hide a random subset of known
    CO(GT) values.

    The real values are retained as ground truth,
    allowing MAE and RMSE to be calculated.
    """

    observed_indices = (
        df.index[
            df[TARGET].notna()
        ]
        .to_numpy()
    )

    rng = np.random.default_rng(
        random_state
    )

    holdout_size = max(
        1,
        int(
            len(observed_indices)
            * holdout_fraction
        ),
    )

    holdout_indices = (
        rng.choice(
            observed_indices,
            size=holdout_size,
            replace=False,
        )
    )

    validation_df = (
        df.copy()
    )

    truth = (
        validation_df.loc[
            holdout_indices,
            TARGET,
        ]
        .copy()
    )

    validation_df.loc[
        holdout_indices,
        TARGET,
    ] = np.nan

    strategies = (
        generate_imputations(
            validation_df
        )
    )

    rows = []

    for strategy_name, completed in strategies.items():

        predicted = (
            completed.loc[
                holdout_indices
            ]
        )

        mae = (
            mean_absolute_error(
                truth,
                predicted,
            )
        )

        rmse = np.sqrt(
            mean_squared_error(
                truth,
                predicted,
            )
        )

        rows.append(
            {
                "strategy": (
                    strategy_name
                ),

                "holdout_count": (
                    holdout_size
                ),

                "mae": round(
                    mae,
                    4,
                ),

                "rmse": round(
                    rmse,
                    4,
                ),
            }
        )

    results = (
        pd.DataFrame(rows)
        .sort_values(
            "rmse"
        )
        .reset_index(
            drop=True
        )
    )

    results[
        "rmse_rank"
    ] = np.arange(
        1,
        len(results) + 1,
    )

    return results


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def run_imputation_analysis() -> None:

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
        "DATAPULSE — MISSING-VALUE IMPUTATION ANALYSIS"
    )
    print("=" * 95)

    missing_count = int(
        df[TARGET].isna().sum()
    )

    missing_percentage = (
        df[TARGET].isna().mean()
        * 100
    )

    print(
        f"\nTarget column: {TARGET}"
    )

    print(
        f"Missing values: "
        f"{missing_count} "
        f"({missing_percentage:.2f}%)"
    )

    print(
        "\nStrategies:"
    )

    print(
        "  1. Median imputation"
    )

    print(
        "  2. Time-aware forward fill"
    )

    print(
        "  3. Standardized 5-neighbor KNN"
    )

    strategies = (
        generate_imputations(df)
    )

    comparison = (
        compare_distributions(
            df,
            strategies,
        )
    )

    validation = (
        validate_imputation_methods(
            df,
            holdout_fraction=0.10,
            random_state=42,
        )
    )

    comparison.to_csv(
        COMPARISON_TABLE,
        index=False,
    )

    validation.to_csv(
        VALIDATION_TABLE,
        index=False,
    )

    create_imputation_plots(
        df,
        strategies,
    )

    print(
        "\nDistribution comparison:"
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    print(
        "\n10% artificial holdout validation:"
    )

    print(
        validation.to_string(
            index=False
        )
    )

    best_method = (
        validation.iloc[0][
            "strategy"
        ]
    )

    print(
        "\nLowest validation RMSE:"
    )

    print(
        f"  {best_method}"
    )

    print(
        "\nNote:"
    )

    print(
        "The final imputation decision should consider "
        "both reconstruction error and distribution "
        "preservation, not RMSE alone."
    )

    print(
        "\nFiles generated:"
    )

    print(
        f"  1. {COMPARISON_TABLE}"
    )

    print(
        f"  2. {VALIDATION_TABLE}"
    )

    print(
        f"  3. Comparison plots: "
        f"{FIGURES_DIR}"
    )

    print(
        "\nImputation analysis complete."
    )

    print("=" * 95)


if __name__ == "__main__":
    run_imputation_analysis()