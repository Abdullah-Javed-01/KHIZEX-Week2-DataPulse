# DataPulse — Exploratory Data Analysis & Statistical Profiling

**Khizex Data Science Internship — Week 2 Build Challenge**

DataPulse is a modular Python pipeline for exploratory data analysis, statistical profiling, missing-value analysis, outlier detection, correlation analysis, distribution analysis, and hypothesis testing using a real-world air-quality dataset.

The project is designed to characterise the dataset honestly before any predictive modelling is attempted.

---

## Dataset

**Dataset:** Air Quality  
**Source:** UCI Machine Learning Repository  
**Original author:** Saverio Vito  
**DOI:** https://doi.org/10.24432/C59K5F  
**Dataset licence:** CC BY 4.0

The dataset contains hourly responses from an air-quality multisensor device together with reference measurements of pollutants and meteorological variables.

After removing empty CSV formatting artefacts:

- Rows: **9,357**
- Original columns: **15**
- Prepared analysis columns: **22**
- Duplicate rows: **0**
- Invalid timestamps: **0**

The raw file stores unavailable measurements using the value `-200`. DataPulse converts these sentinel values to proper missing values before analysis.

---

## Original Column Inventory

| Column | Description / Role |
|---|---|
| Date | Observation date |
| Time | Observation time |
| CO(GT) | Carbon monoxide reference measurement |
| PT08.S1(CO) | Sensor response |
| NMHC(GT) | Non-methane hydrocarbon reference measurement |
| C6H6(GT) | Benzene reference measurement |
| PT08.S2(NMHC) | Sensor response |
| NOx(GT) | Nitrogen oxides reference measurement |
| PT08.S3(NOx) | Sensor response |
| NO2(GT) | Nitrogen dioxide reference measurement |
| PT08.S4(NO2) | Sensor response |
| PT08.S5(O3) | Sensor response |
| T | Temperature |
| RH | Relative humidity |
| AH | Absolute humidity |

DataPulse also derives:

- `datetime`
- `hour`
- `day_of_week`
- `month_name`
- `season`
- `time_of_day`
- `is_weekend`

---

## Missing-Value Profile

| Column | Missing Count | Missing % |
|---|---:|---:|
| NMHC(GT) | 8,443 | 90.23% |
| CO(GT) | 1,683 | 17.99% |
| NO2(GT) | 1,642 | 17.55% |
| NOx(GT) | 1,639 | 17.52% |
| PT08.S1(CO) | 366 | 3.91% |
| C6H6(GT) | 366 | 3.91% |
| PT08.S2(NMHC) | 366 | 3.91% |
| PT08.S3(NOx) | 366 | 3.91% |
| PT08.S4(NO2) | 366 | 3.91% |
| PT08.S5(O3) | 366 | 3.91% |
| T | 366 | 3.91% |
| RH | 366 | 3.91% |
| AH | 366 | 3.91% |

`NMHC(GT)` is explicitly flagged because its missing-value rate exceeds 20%.

---

## Imputation Decision

`CO(GT)` was selected for the detailed imputation experiment because 17.99% of its observations are missing.

Three strategies were compared:

1. Median imputation
2. Time-aware forward fill
3. Standardized five-neighbour KNN imputation

### Artificial Holdout Validation

| Method | MAE | RMSE |
|---|---:|---:|
| KNN | 0.5555 | 0.8673 |
| Forward Fill | 0.6096 | 0.9414 |
| Median | 1.1519 | 1.6161 |

**Selected strategy: KNN.**

KNN produced the lowest validation error and the closest imputed distribution among the three tested approaches.

Median imputation was not selected because assigning all missing observations the same value severely reduces variance.

The prepared dataset itself is not silently overwritten with imputed values. The experiment documents the preferred strategy for future modelling.

Because `NMHC(GT)` is approximately 90% missing, it is treated as a high-risk feature and excluded from the KNN predictor set.

---

## Distribution Analysis

A histogram with KDE is generated for every numeric feature.

Strongly right-skewed variables include:

- `CO(GT)`
- `NMHC(GT)`
- `C6H6(GT)`
- `NOx(GT)`
- `PT08.S3(NOx)`

A `log1p` transformation substantially reduced skewness for all five.

Example:

| Feature | Original Skew | log1p Skew |
|---|---:|---:|
| CO(GT) | 1.3698 | 0.2246 |
| NMHC(GT) | 1.5570 | -0.1472 |
| C6H6(GT) | 1.3615 | -0.2332 |
| NOx(GT) | 1.7158 | -0.2681 |
| PT08.S3(NOx) | 1.1017 | 0.0265 |

---

## Correlation Analysis

Pearson correlation is calculated across all numeric features.

**33 feature pairs** have `|r| > 0.70`.

The strongest relationship is:

`C6H6(GT)` ↔ `PT08.S2(NMHC)`

**r = 0.9820**

This relationship is based on 96.09% of observations.

Strong correlations are treated as associations rather than evidence of causation. Sensor responses and pollutant measurements may share common environmental drivers, emission sources, and measurement relationships.

Correlations involving `NMHC(GT)` receive additional caution because they are generally based on less than 10% of the full dataset.

---

## Outlier Analysis

Every numeric feature is analysed using:

- IQR fence: `Q1 - 1.5 × IQR` to `Q3 + 1.5 × IQR`
- Z-score threshold: `|z| > 3`

No rows are silently removed.

Five strongly skewed variables are marked **TRANSFORM**:

- CO(GT)
- NMHC(GT)
- C6H6(GT)
- NOx(GT)
- PT08.S3(NOx)

Nine other numeric variables are marked **RETAIN**.

Extreme pollution measurements may represent genuine environmental events rather than invalid observations, so automatic deletion or capping is avoided.

---

## Statistical Hypothesis Tests

### Hypothesis 1 — Weekday vs Weekend CO

**H0:** Mean CO concentration is the same on weekdays and weekends.  
**H1:** Mean CO concentration differs between weekdays and weekends.

Test:

**Welch independent-samples t-test on `log1p(CO(GT))`**

Results:

- Weekday mean CO: **2.3593**
- Weekend mean CO: **1.6546**
- t = **21.0447**
- p = **2.110 × 10⁻⁹⁴**
- Cohen's d = **0.483**
- Decision: **Reject H0**

Weekday CO concentrations are statistically significantly higher than weekend concentrations.

---

### Hypothesis 2 — Seasonal NOx

**H0:** Mean NOx concentration is equal across seasons.  
**H1:** At least one season has a different mean NOx concentration.

Test:

**One-way ANOVA on `log1p(NOx(GT))`**

Results:

- Autumn mean NOx: **358.97**
- Spring mean NOx: **189.55**
- Summer mean NOx: **111.41**
- Winter mean NOx: **359.72**
- F = **1060.3074**
- p < **1 × 10⁻³⁰⁰**
- Eta-squared = **0.292**
- Decision: **Reject H0**

Season has a large association with NOx concentration, with Autumn and Winter showing the highest observed levels.

---

## Project Structure

```text
KHIZEX-Week2-DataPulse/
│
├── data/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── raw/
│   │   └── AirQualityUCI.csv
│   └── processed/
│       └── air_quality_prepared.csv
│
├── profiling/
│   ├── __init__.py
│   └── profiler.py
│
├── analysis/
│   ├── __init__.py
│   ├── distributions.py
│   ├── correlation.py
│   ├── outliers.py
│   ├── imputation.py
│   ├── group_patterns.py
│   └── hypothesis_tests.py
│
├── reports/
│   ├── __init__.py
│   ├── build_report.py
│   ├── figures/
│   ├── tables/
│   ├── insight_narrative.md
│   ├── hypothesis_test_report.md
│   └── results_report.md
│
├── notebooks/
│
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Reproduce the Complete Analysis

From the project root run:

```bash
python run_pipeline.py
```

The command performs:

1. Raw data validation
2. Missing-sentinel conversion
3. Temporal feature engineering
4. Per-column profiling
5. Distribution analysis
6. Skew transformation comparison
7. Correlation analysis
8. IQR and Z-score outlier detection
9. Three-method imputation comparison
10. Statistical hypothesis testing
11. Final Markdown report generation

A successful run ends with:

```text
DATAPULSE PIPELINE: PASS
```

---

## Main Outputs

### Tables

Generated under:

```text
reports/tables/
```

including:

- `column_profile.csv`
- `categorical_top10_frequencies.csv`
- `distribution_analysis.csv`
- `transformation_comparison.csv`
- `correlation_matrix.csv`
- `high_correlation_pairs.csv`
- `outlier_analysis.csv`
- `imputation_comparison.csv`
- `imputation_validation.csv`
- `hypothesis_test_results.csv`

### Visualisations

Generated under:

```text
reports/figures/
```

including:

- Histogram + KDE plots
- Transformation comparisons
- Correlation heatmap
- Box plots
- Imputation comparison plots

### Reports

- `reports/results_report.md`
- `reports/insight_narrative.md`
- `reports/hypothesis_test_report.md`

---

## Key Limitations

1. `NMHC(GT)` contains approximately 90% missing values.
2. Several reference pollutant variables contain roughly 17–18% missing observations.
3. Correlation does not establish causation.
4. Extreme pollution readings may represent real pollution events.
5. The dataset is hourly time-series data, so neighbouring observations may not be statistically independent.
6. Any future predictive modelling should use time-aware validation rather than blindly applying random train/test splitting.

---

## Internship Assignment

Developed for:

**Khizex Data Science Internship — Summer 2026**  
**Week 2: DataPulse — Exploratory Data Analysis & Statistical Foundations**