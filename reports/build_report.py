from pathlib import Path
import re

import pandas as pd


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = BASE_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"

OUTPUT_PATH = (
    REPORTS_DIR / "results_report.md"
)

INSIGHT_PATH = (
    REPORTS_DIR / "insight_narrative.md"
)


# ---------------------------------------------------------
# Input tables
# ---------------------------------------------------------

PROFILE_PATH = (
    TABLES_DIR / "column_profile.csv"
)

DISTRIBUTION_PATH = (
    TABLES_DIR / "distribution_analysis.csv"
)

TRANSFORMATION_PATH = (
    TABLES_DIR / "transformation_comparison.csv"
)

HIGH_CORRELATION_PATH = (
    TABLES_DIR / "high_correlation_pairs.csv"
)

OUTLIER_PATH = (
    TABLES_DIR / "outlier_analysis.csv"
)

IMPUTATION_PATH = (
    TABLES_DIR / "imputation_comparison.csv"
)

IMPUTATION_VALIDATION_PATH = (
    TABLES_DIR / "imputation_validation.csv"
)

HYPOTHESIS_PATH = (
    TABLES_DIR / "hypothesis_test_results.csv"
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def safe_filename(name: str) -> str:
    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        name,
    ).strip("_")


def format_value(value) -> str:
    """
    Format values cleanly for Markdown tables.
    """

    if pd.isna(value):
        return ""

    if isinstance(value, float):

        if value == 0:
            return "0"

        if abs(value) < 0.001:
            return f"{value:.3e}"

        return f"{value:.4f}"

    return str(value)


def markdown_table(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> str:
    """
    Convert a DataFrame to a Markdown table
    without requiring the tabulate package.
    """

    if columns is not None:
        df = df[columns].copy()

    headers = [
        str(column).replace("|", "\\|")
        for column in df.columns
    ]

    header_line = (
        "| "
        + " | ".join(headers)
        + " |"
    )

    separator_line = (
        "| "
        + " | ".join(
            ["---"] * len(headers)
        )
        + " |"
    )

    rows = []

    for _, row in df.iterrows():

        values = []

        for value in row:

            text = (
                format_value(value)
                .replace("|", "\\|")
                .replace("\n", " ")
            )

            values.append(text)

        rows.append(
            "| "
            + " | ".join(values)
            + " |"
        )

    return "\n".join(
        [
            header_line,
            separator_line,
            *rows,
        ]
    )


# ---------------------------------------------------------
# Correlation interpretation
# ---------------------------------------------------------

POLLUTANTS = {
    "CO(GT)",
    "NMHC(GT)",
    "C6H6(GT)",
    "NOx(GT)",
    "NO2(GT)",
}


def is_sensor(feature: str) -> bool:
    return feature.startswith("PT08.")


def interpret_correlation_pair(
    feature_1: str,
    feature_2: str,
    pairwise_percentage: float,
) -> tuple[str, str]:

    if pairwise_percentage < 50:

        return (
            "Data-quality caution",
            (
                "The relationship is based on less than "
                "half of the dataset, mainly because of "
                "severe missingness. The coefficient may "
                "not represent the full time period and "
                "should not be interpreted causally."
            ),
        )

    sensor_1 = is_sensor(feature_1)
    sensor_2 = is_sensor(feature_2)

    pollutant_1 = feature_1 in POLLUTANTS
    pollutant_2 = feature_2 in POLLUTANTS

    if sensor_1 and sensor_2:

        return (
            "Confounded/shared sensor response",
            (
                "Both sensors observe the same surrounding "
                "air mixture and environmental conditions. "
                "Their association is likely driven by "
                "shared conditions rather than one sensor "
                "causing the other."
            ),
        )

    if (
        (sensor_1 and pollutant_2)
        or (sensor_2 and pollutant_1)
    ):

        return (
            "Measurement linkage / confounded",
            (
                "The sensor response and pollutant level "
                "are expected to co-vary because the sensor "
                "is responding to the surrounding gas "
                "mixture. Other pollutants and weather may "
                "also influence both measurements."
            ),
        )

    if pollutant_1 and pollutant_2:

        return (
            "Confounded/shared pollution sources",
            (
                "The pollutants may rise and fall together "
                "because of common emission sources, traffic, "
                "weather, or atmospheric conditions. "
                "Correlation alone does not show that one "
                "pollutant causes the other."
            ),
        )

    return (
        "Associational / potentially confounded",
        (
            "The relationship may reflect common temporal "
            "or environmental influences. It should be "
            "treated as association rather than evidence "
            "of direct causation."
        ),
    )


def build_correlation_commentary(
    high_corr: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for _, row in high_corr.iterrows():

        relationship_type, discussion = (
            interpret_correlation_pair(
                row["feature_1"],
                row["feature_2"],
                row["pairwise_percentage"],
            )
        )

        rows.append(
            {
                "feature_1": row["feature_1"],
                "feature_2": row["feature_2"],
                "r": row["correlation_r"],
                "pairwise_%": (
                    row["pairwise_percentage"]
                ),
                "interpretation": (
                    relationship_type
                ),
                "discussion": discussion,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Hypothesis summary
# ---------------------------------------------------------

def build_hypothesis_summary(
    hypothesis: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for _, row in hypothesis.iterrows():

        p_value = row["p_value"]

        if p_value == 0:
            p_text = "< 1e-300"

        elif p_value < 0.001:
            p_text = f"{p_value:.3e}"

        else:
            p_text = f"{p_value:.6f}"

        rows.append(
            {
                "ID": row["hypothesis_id"],
                "Test": row["test"],
                "Statistic": row["test_statistic"],
                "p-value": p_text,
                "Effect size": (
                    f"{row['effect_size_name']} = "
                    f"{row['effect_size']} "
                    f"({row['effect_interpretation']})"
                ),
                "Decision": row["decision"],
                "Domain conclusion": (
                    row["domain_conclusion"]
                ),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Build final Markdown report
# ---------------------------------------------------------

def build_results_report() -> None:

    profile = pd.read_csv(
        PROFILE_PATH
    )

    distribution = pd.read_csv(
        DISTRIBUTION_PATH
    )

    transformation = pd.read_csv(
        TRANSFORMATION_PATH
    )

    high_corr = pd.read_csv(
        HIGH_CORRELATION_PATH
    )

    outliers = pd.read_csv(
        OUTLIER_PATH
    )

    imputation = pd.read_csv(
        IMPUTATION_PATH
    )

    validation = pd.read_csv(
        IMPUTATION_VALIDATION_PATH
    )

    hypothesis = pd.read_csv(
        HYPOTHESIS_PATH
    )

    correlation_commentary = (
        build_correlation_commentary(
            high_corr
        )
    )

    hypothesis_summary = (
        build_hypothesis_summary(
            hypothesis
        )
    )

    lines = [
        "# DataPulse — Exploratory Data Analysis & Statistical Profiling Report",
        "",
        "## 1. Dataset Scope",
        "",
        (
            "The analysis uses the UCI Air Quality dataset. "
            "After removing completely empty CSV artefacts, "
            "the dataset contains **9,357 hourly observations** "
            "and **15 original variables**. Temporal feature "
            "engineering expands the prepared analysis dataset "
            "to **22 columns**."
        ),
        "",
        (
            "The raw dataset uses `-200` to represent unavailable "
            "sensor measurements. These values were converted to "
            "proper missing values before analysis. No duplicate "
            "observations were found."
        ),
        "",
        "## 2. Per-Column Profiling",
        "",
        markdown_table(
            profile,
            [
                "column",
                "logical_type",
                "cardinality",
                "missing_count",
                "missing_percentage",
                "high_missing_flag",
            ],
        ),
        "",
        (
            "**Data-quality warning:** `NMHC(GT)` is missing "
            "**90.23%** of its observations and therefore requires "
            "special caution in any downstream modelling."
        ),
        "",
        "## 3. Distribution Analysis",
        "",
        markdown_table(
            distribution,
            [
                "column",
                "observed_count",
                "missing_count",
                "skewness",
                "kurtosis",
                "distribution_shape",
            ],
        ),
        "",
        (
            "Histograms with kernel density estimation (KDE) were "
            "generated for every numeric feature. KDE provides a "
            "smoothed view of the distribution shape."
        ),
        "",
    ]

    # Distribution charts
    for _, row in distribution.iterrows():

        column = row["column"]

        filename = (
            safe_filename(column)
            + "_distribution.png"
        )

        lines.extend(
            [
                f"### {column}",
                "",
                (
                    f"![Distribution of {column}]"
                    f"(figures/distributions/{filename})"
                ),
                "",
                (
                    f"*Caption: {column} is classified as "
                    f"{row['distribution_shape']} with "
                    f"skewness {row['skewness']:.4f}.*"
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Transformation Comparison",
            "",
            markdown_table(
                transformation,
                [
                    "column",
                    "transformation",
                    "original_skewness",
                    "transformed_skewness",
                    "absolute_skew_reduction",
                    "improved_normality",
                ],
            ),
            "",
            (
                "The five strongly right-skewed variables all "
                "became substantially more symmetric after the "
                "`log1p` transformation. This is useful for "
                "statistical methods and model families that "
                "perform better when extreme skew is reduced."
            ),
            "",
            "## 5. Correlation Analysis",
            "",
            "![Correlation Heatmap](figures/correlation_heatmap.png)",
            "",
            (
                "*Caption: Pearson correlation coefficients between "
                "all numeric features. Values closer to ±1 indicate "
                "stronger linear association.*"
            ),
            "",
            (
                f"A total of **{len(high_corr)} feature pairs** "
                "have an absolute Pearson correlation above 0.70."
            ),
            "",
        ]
    )

    strongest = high_corr.iloc[0]

    lines.extend(
        [
            (
                f"The strongest relationship is between "
                f"`{strongest['feature_1']}` and "
                f"`{strongest['feature_2']}` "
                f"(r = {strongest['correlation_r']:.4f}), "
                f"based on {strongest['pairwise_percentage']:.2f}% "
                "of observations."
            ),
            "",
            (
                "Correlation is treated as association rather than "
                "proof of causation. Pollutant concentrations, "
                "sensor responses, traffic patterns, meteorological "
                "conditions, and common emission sources can all "
                "create strong relationships."
            ),
            "",
            "### High-Correlation Pair Commentary",
            "",
            markdown_table(
                correlation_commentary
            ),
            "",
            "## 6. Outlier Detection & Decisions",
            "",
            markdown_table(
                outliers,
                [
                    "column",
                    "observed_count",
                    "iqr_outliers",
                    "iqr_outlier_percentage",
                    "zscore_outliers",
                    "zscore_outlier_percentage",
                    "method_overlap",
                    "decision",
                ],
            ),
            "",
            (
                "Both the 1.5×IQR rule and |z| > 3 were applied "
                "to every numeric feature. No observations were "
                "silently removed or capped. Strongly skewed "
                "pollutant/sensor variables were marked for "
                "transformation where appropriate, while plausible "
                "environmental extremes were retained."
            ),
            "",
            "## 7. Missing-Value Strategy",
            "",
            (
                "`CO(GT)` was selected for the required imputation "
                "experiment because **17.99%** of its measurements "
                "are missing."
            ),
            "",
            markdown_table(
                imputation
            ),
            "",
            "### Artificial Holdout Validation",
            "",
            markdown_table(
                validation
            ),
            "",
            (
                "**Selected strategy: KNN imputation.** It produced "
                "the lowest MAE and RMSE and the smallest KS "
                "statistic of the three approaches, while preserving "
                "substantially more distributional variation than "
                "median imputation."
            ),
            "",
            "### Imputation Comparison Plots",
            "",
            "![Median Imputation](figures/imputation/CO_GT_Median_comparison.png)",
            "",
            (
                "*Caption: Observed CO values compared with values "
                "generated through median imputation.*"
            ),
            "",
            "![Forward Fill](figures/imputation/CO_GT_Forward_Fill_comparison.png)",
            "",
            (
                "*Caption: Observed CO values compared with "
                "time-aware forward-filled values.*"
            ),
            "",
            "![KNN Imputation](figures/imputation/CO_GT_KNN_comparison.png)",
            "",
            (
                "*Caption: Observed CO values compared with "
                "standardized five-neighbour KNN-imputed values.*"
            ),
            "",
            "## 8. Statistical Hypothesis Tests",
            "",
            markdown_table(
                hypothesis_summary
            ),
            "",
            (
                "The weekday/weekend CO comparison rejects the null "
                "hypothesis and shows higher CO on weekdays. The "
                "seasonal NOx analysis also rejects the null "
                "hypothesis and shows a large seasonal effect, with "
                "Autumn and Winter displaying the highest average "
                "NOx concentrations."
            ),
            "",
            (
                "Detailed H0/H1 statements and test justifications "
                "are available in `hypothesis_test_report.md`."
            ),
            "",
            "## 9. Key Data-Quality Risks",
            "",
            (
                "- `NMHC(GT)` has 90.23% missingness, making "
                "relationships involving that feature substantially "
                "less reliable."
            ),
            (
                "- CO, NOx, and NO2 each contain roughly 17–18% "
                "missing observations."
            ),
            (
                "- Extreme pollution values may represent genuine "
                "events and should not automatically be deleted."
            ),
            (
                "- The observations are hourly, so temporal "
                "dependence should be considered before predictive "
                "modelling or random train/test splitting."
            ),
            "",
        ]
    )

    # Append stakeholder narrative if it exists
    if INSIGHT_PATH.exists():

        narrative = (
            INSIGHT_PATH
            .read_text(
                encoding="utf-8"
            )
            .strip()
        )

        narrative_lines = (
            narrative.splitlines()
        )

        if (
            narrative_lines
            and narrative_lines[0].startswith("#")
        ):
            narrative_lines = (
                narrative_lines[1:]
            )

        lines.extend(
            [
                "## 10. Stakeholder Insight Narrative",
                "",
                "\n".join(
                    narrative_lines
                ).strip(),
                "",
            ]
        )

    lines.extend(
        [
            "## 11. Reproducibility",
            "",
            "The complete analysis can be reproduced from the raw dataset with:",
            "",
            "```bash",
            "python run_pipeline.py",
            "```",
            "",
        ]
    )

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(
        f"Final results report created:\n"
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    build_results_report()