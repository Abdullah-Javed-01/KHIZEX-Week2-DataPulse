from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, ttest_ind

from profiling.profiler import load_prepared_data


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TABLES_DIR = (
    BASE_DIR
    / "reports"
    / "tables"
)

REPORTS_DIR = (
    BASE_DIR
    / "reports"
)

RESULTS_PATH = (
    TABLES_DIR
    / "hypothesis_test_results.csv"
)

REPORT_PATH = (
    REPORTS_DIR
    / "hypothesis_test_report.md"
)


ALPHA = 0.05


# ---------------------------------------------------------
# Effect size: Cohen's d
# ---------------------------------------------------------

def cohens_d(
    group_1: np.ndarray,
    group_2: np.ndarray,
) -> float:
    """
    Calculate Cohen's d using pooled standard deviation.
    """

    n1 = len(group_1)
    n2 = len(group_2)

    mean1 = np.mean(group_1)
    mean2 = np.mean(group_2)

    var1 = np.var(
        group_1,
        ddof=1,
    )

    var2 = np.var(
        group_2,
        ddof=1,
    )

    pooled_variance = (
        (
            (n1 - 1) * var1
            + (n2 - 1) * var2
        )
        / (n1 + n2 - 2)
    )

    pooled_std = np.sqrt(
        pooled_variance
    )

    if pooled_std == 0:
        return 0.0

    return (
        mean1 - mean2
    ) / pooled_std


def interpret_cohens_d(
    d: float,
) -> str:

    magnitude = abs(d)

    if magnitude < 0.2:
        return "negligible"

    if magnitude < 0.5:
        return "small"

    if magnitude < 0.8:
        return "medium"

    return "large"


# ---------------------------------------------------------
# Effect size: Eta squared
# ---------------------------------------------------------

def eta_squared(
    groups: list[np.ndarray],
) -> float:
    """
    Calculate eta-squared for one-way ANOVA:

        eta² = SS_between / SS_total
    """

    all_values = np.concatenate(
        groups
    )

    grand_mean = (
        np.mean(all_values)
    )

    ss_between = sum(
        len(group)
        * (
            np.mean(group)
            - grand_mean
        ) ** 2
        for group in groups
    )

    ss_total = np.sum(
        (
            all_values
            - grand_mean
        ) ** 2
    )

    if ss_total == 0:
        return 0.0

    return (
        ss_between
        / ss_total
    )


def interpret_eta_squared(
    eta2: float,
) -> str:

    if eta2 < 0.01:
        return "negligible"

    if eta2 < 0.06:
        return "small"

    if eta2 < 0.14:
        return "medium"

    return "large"


# ---------------------------------------------------------
# Hypothesis 1
# ---------------------------------------------------------

def test_weekday_weekend_co(
    df: pd.DataFrame,
) -> dict:
    """
    H0:
    Mean CO concentration does not differ between
    weekdays and weekends.

    H1:
    Mean CO concentration differs between
    weekdays and weekends.

    Welch's t-test is applied after log1p
    transformation because CO(GT) was strongly
    right-skewed in the raw data.
    """

    weekday_raw = (
        df.loc[
            df["is_weekend"]
            == "Weekday",
            "CO(GT)",
        ]
        .dropna()
        .to_numpy()
    )

    weekend_raw = (
        df.loc[
            df["is_weekend"]
            == "Weekend",
            "CO(GT)",
        ]
        .dropna()
        .to_numpy()
    )

    weekday_log = (
        np.log1p(
            weekday_raw
        )
    )

    weekend_log = (
        np.log1p(
            weekend_raw
        )
    )

    result = ttest_ind(
        weekday_log,
        weekend_log,
        equal_var=False,
        alternative="two-sided",
    )

    d = cohens_d(
        weekday_log,
        weekend_log,
    )

    reject = (
        result.pvalue < ALPHA
    )

    return {
        "hypothesis_id": "H1",
        "question": (
            "Does CO(GT) differ between "
            "weekdays and weekends?"
        ),
        "null_hypothesis": (
            "Mean CO concentration is the same "
            "on weekdays and weekends."
        ),
        "alternative_hypothesis": (
            "Mean CO concentration differs "
            "between weekdays and weekends."
        ),
        "test": (
            "Welch independent-samples t-test "
            "on log1p(CO(GT))"
        ),
        "test_reason": (
            "There are two independent groups. "
            "CO(GT) was strongly right-skewed, so "
            "log1p transformation was used before "
            "testing. Welch's test avoids assuming "
            "equal variances."
        ),

        "group_1": "Weekday",
        "group_1_n": len(
            weekday_raw
        ),
        "group_1_original_mean": round(
            np.mean(weekday_raw),
            4,
        ),
        "group_1_original_median": round(
            np.median(weekday_raw),
            4,
        ),

        "group_2": "Weekend",
        "group_2_n": len(
            weekend_raw
        ),
        "group_2_original_mean": round(
            np.mean(weekend_raw),
            4,
        ),
        "group_2_original_median": round(
            np.median(weekend_raw),
            4,
        ),

        "test_statistic": round(
            float(result.statistic),
            4,
        ),
        "p_value": float(
            result.pvalue
        ),

        "effect_size_name": (
            "Cohen's d"
        ),
        "effect_size": round(
            float(d),
            4,
        ),
        "effect_interpretation": (
            interpret_cohens_d(d)
        ),

        "alpha": ALPHA,
        "decision": (
            "Reject H0"
            if reject
            else "Fail to reject H0"
        ),

        "domain_conclusion": (
            (
                "Weekday and weekend CO concentrations "
                "show a statistically significant "
                "difference. Descriptively, weekday "
                "CO is higher than weekend CO."
            )
            if reject
            else
            (
                "The analysis does not provide "
                "sufficient evidence of a weekday/"
                "weekend difference in CO."
            )
        ),
    }


# ---------------------------------------------------------
# Hypothesis 2
# ---------------------------------------------------------

def test_seasonal_nox(
    df: pd.DataFrame,
) -> dict:
    """
    H0:
    Mean NOx concentration is equal across seasons.

    H1:
    At least one season has a different mean NOx
    concentration.

    One-way ANOVA is applied to log1p(NOx),
    because the original NOx distribution was
    strongly right-skewed.
    """

    season_order = [
        "Autumn",
        "Spring",
        "Summer",
        "Winter",
    ]

    raw_groups = {}

    transformed_groups = []

    for season in season_order:

        values = (
            df.loc[
                df["season"]
                == season,
                "NOx(GT)",
            ]
            .dropna()
            .to_numpy()
        )

        raw_groups[
            season
        ] = values

        transformed_groups.append(
            np.log1p(
                values
            )
        )

    result = f_oneway(
        *transformed_groups
    )

    eta2 = eta_squared(
        transformed_groups
    )

    reject = (
        result.pvalue < ALPHA
    )

    means = {
        season: round(
            np.mean(
                raw_groups[
                    season
                ]
            ),
            4,
        )
        for season in season_order
    }

    medians = {
        season: round(
            np.median(
                raw_groups[
                    season
                ]
            ),
            4,
        )
        for season in season_order
    }

    sample_sizes = {
        season: len(
            raw_groups[
                season
            ]
        )
        for season in season_order
    }

    return {
        "hypothesis_id": "H2",

        "question": (
            "Does NOx(GT) differ across seasons?"
        ),

        "null_hypothesis": (
            "Mean NOx concentration is equal "
            "across Autumn, Spring, Summer, "
            "and Winter."
        ),

        "alternative_hypothesis": (
            "At least one season has a different "
            "mean NOx concentration."
        ),

        "test": (
            "One-way ANOVA on log1p(NOx(GT))"
        ),

        "test_reason": (
            "There are four seasonal groups. "
            "NOx(GT) was strongly right-skewed, "
            "and the earlier log1p transformation "
            "substantially improved symmetry, "
            "making ANOVA more appropriate."
        ),

        "group_1": "Autumn",
        "group_1_n": sample_sizes[
            "Autumn"
        ],
        "group_1_original_mean": means[
            "Autumn"
        ],
        "group_1_original_median": medians[
            "Autumn"
        ],

        "group_2": "Spring",
        "group_2_n": sample_sizes[
            "Spring"
        ],
        "group_2_original_mean": means[
            "Spring"
        ],
        "group_2_original_median": medians[
            "Spring"
        ],

        "group_3": "Summer",
        "group_3_n": sample_sizes[
            "Summer"
        ],
        "group_3_original_mean": means[
            "Summer"
        ],
        "group_3_original_median": medians[
            "Summer"
        ],

        "group_4": "Winter",
        "group_4_n": sample_sizes[
            "Winter"
        ],
        "group_4_original_mean": means[
            "Winter"
        ],
        "group_4_original_median": medians[
            "Winter"
        ],

        "test_statistic": round(
            float(result.statistic),
            4,
        ),

        "p_value": float(
            result.pvalue
        ),

        "effect_size_name": (
            "Eta-squared"
        ),

        "effect_size": round(
            float(eta2),
            4,
        ),

        "effect_interpretation": (
            interpret_eta_squared(
                eta2
            )
        ),

        "alpha": ALPHA,

        "decision": (
            "Reject H0"
            if reject
            else "Fail to reject H0"
        ),

        "domain_conclusion": (
            (
                "NOx concentrations differ "
                "significantly across seasons. "
                "Descriptively, Autumn and Winter "
                "show the highest NOx levels, while "
                "Summer shows the lowest."
            )
            if reject
            else
            (
                "The analysis does not provide "
                "sufficient evidence that seasonal "
                "NOx means differ."
            )
        ),
    }


# ---------------------------------------------------------
# Markdown report
# ---------------------------------------------------------

def create_markdown_report(
    results: list[dict],
) -> None:

    lines = [
        "# DataPulse — Hypothesis Test Results",
        "",
        (
            "Significance level: "
            f"α = {ALPHA}"
        ),
        "",
    ]

    for result in results:

        lines.extend(
            [
                (
                    f"## {result['hypothesis_id']} — "
                    f"{result['question']}"
                ),
                "",
                (
                    "**H0:** "
                    f"{result['null_hypothesis']}"
                ),
                "",
                (
                    "**H1:** "
                    f"{result['alternative_hypothesis']}"
                ),
                "",
                (
                    "**Test:** "
                    f"{result['test']}"
                ),
                "",
                (
                    "**Why this test:** "
                    f"{result['test_reason']}"
                ),
                "",
                (
                    "**Test statistic:** "
                    f"{result['test_statistic']}"
                ),
                "",
                (
                    "**p-value:** "
                    + (
                        "< 1e-300"
                        if result["p_value"] == 0
                        else (
                            f"{result['p_value']:.3e}"
                            if result["p_value"] < 0.001
                            else f"{result['p_value']:.6f}"
                        )
                    )
                ),
                "",
                (
                    "**Effect size:** "
                    f"{result['effect_size_name']} = "
                    f"{result['effect_size']} "
                    f"({result['effect_interpretation']})"
                ),
                "",
                (
                    "**Decision:** "
                    f"{result['decision']} "
                    f"at α = {ALPHA}"
                ),
                "",
                (
                    "**Interpretation:** "
                    f"{result['domain_conclusion']}"
                ),
                "",
            ]
        )

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ---------------------------------------------------------
# Console display
# ---------------------------------------------------------

def print_test_result(
    result: dict,
) -> None:

    print(
        f"\n{result['hypothesis_id']} — "
        f"{result['question']}"
    )

    print("-" * 85)

    print(
        f"H0: "
        f"{result['null_hypothesis']}"
    )

    print(
        f"H1: "
        f"{result['alternative_hypothesis']}"
    )

    print(
        f"\nTest: "
        f"{result['test']}"
    )

    print(
        f"Reason: "
        f"{result['test_reason']}"
    )

    print(
        f"\nTest statistic: "
        f"{result['test_statistic']}"
    )

    p_value = result["p_value"]

    if p_value == 0:
        p_text = "< 1e-300"
    elif p_value < 0.001:
        p_text = f"{p_value:.3e}"
    else:
        p_text = f"{p_value:.6f}"

    print(
        f"p-value: {p_text}"
    )

    print(
        f"{result['effect_size_name']}: "
        f"{result['effect_size']} "
        f"({result['effect_interpretation']})"
    )

    print(
        f"Decision: "
        f"{result['decision']}"
    )

    print(
        f"Conclusion: "
        f"{result['domain_conclusion']}"
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def run_hypothesis_tests() -> None:

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_prepared_data()

    print("=" * 95)
    print(
        "DATAPULSE — STATISTICAL HYPOTHESIS TESTING"
    )
    print("=" * 95)

    hypothesis_1 = (
        test_weekday_weekend_co(
            df
        )
    )

    hypothesis_2 = (
        test_seasonal_nox(
            df
        )
    )

    results = [
        hypothesis_1,
        hypothesis_2,
    ]

    for result in results:

        print_test_result(
            result
        )

    results_df = (
        pd.DataFrame(
            results
        )
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    create_markdown_report(
        results
    )

    print(
        "\nFiles generated:"
    )

    print(
        f"  1. {RESULTS_PATH}"
    )

    print(
        f"  2. {REPORT_PATH}"
    )

    print(
        "\nHypothesis testing complete."
    )

    print("=" * 95)


if __name__ == "__main__":
    run_hypothesis_tests()