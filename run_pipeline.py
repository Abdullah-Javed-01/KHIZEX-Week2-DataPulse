from datetime import datetime
import sys
import traceback

from data.data_loader import prepare_data
from profiling.profiler import run_profiling
from analysis.distributions import (
    run_distribution_analysis,
)
from analysis.correlation import (
    run_correlation_analysis,
)
from analysis.outliers import (
    run_outlier_analysis,
)
from analysis.imputation import (
    run_imputation_analysis,
)
from analysis.hypothesis_tests import (
    run_hypothesis_tests,
)
from reports.build_report import (
    build_results_report,
)


def run_stage(
    number: int,
    total: int,
    name: str,
    function,
) -> None:

    print("\n")
    print("#" * 100)
    print(
        f"[{number}/{total}] {name}"
    )
    print("#" * 100)

    function()

    print(
        f"\n✓ Completed: {name}"
    )


def main() -> None:

    start_time = datetime.now()

    print("=" * 100)
    print(
        "DATAPULSE — END-TO-END EDA & "
        "STATISTICAL PROFILING PIPELINE"
    )
    print("=" * 100)

    print(
        f"Started: "
        f"{start_time.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    stages = [
        (
            "Raw data validation and preparation",
            prepare_data,
        ),
        (
            "Per-column profiling",
            run_profiling,
        ),
        (
            "Distribution and transformation analysis",
            run_distribution_analysis,
        ),
        (
            "Correlation analysis",
            run_correlation_analysis,
        ),
        (
            "Outlier detection and handling",
            run_outlier_analysis,
        ),
        (
            "Missing-value imputation comparison",
            run_imputation_analysis,
        ),
        (
            "Statistical hypothesis testing",
            run_hypothesis_tests,
        ),
        (
            "Final results report generation",
            build_results_report,
        ),
    ]

    total = len(stages)

    try:

        for number, (
            name,
            function,
        ) in enumerate(
            stages,
            start=1,
        ):

            run_stage(
                number,
                total,
                name,
                function,
            )

    except Exception as exc:

        print("\n" + "=" * 100)

        print(
            "DATAPULSE PIPELINE: FAILED"
        )

        print("=" * 100)

        print(
            f"\nStage error: {exc}"
        )

        print("\nTraceback:")

        traceback.print_exc()

        sys.exit(1)

    end_time = datetime.now()

    elapsed = (
        end_time
        - start_time
    )

    print("\n")
    print("=" * 100)
    print(
        "DATAPULSE PIPELINE: PASS"
    )
    print("=" * 100)

    print(
        "\nAll stages completed successfully."
    )

    print(
        f"Finished: "
        f"{end_time.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    print(
        f"Elapsed time: "
        f"{elapsed}"
    )

    print(
        "\nFinal outputs:"
    )

    print(
        "  • data/processed/air_quality_prepared.csv"
    )

    print(
        "  • reports/tables/"
    )

    print(
        "  • reports/figures/"
    )

    print(
        "  • reports/hypothesis_test_report.md"
    )

    print(
        "  • reports/insight_narrative.md"
    )

    print(
        "  • reports/results_report.md"
    )

    print("\nReady for submission.")
    print("=" * 100)


if __name__ == "__main__":
    main()