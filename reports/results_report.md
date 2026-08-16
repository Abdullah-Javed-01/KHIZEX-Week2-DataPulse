# DataPulse — Exploratory Data Analysis & Statistical Profiling Report

## 1. Dataset Scope

The analysis uses the UCI Air Quality dataset. After removing completely empty CSV artefacts, the dataset contains **9,357 hourly observations** and **15 original variables**. Temporal feature engineering expands the prepared analysis dataset to **22 columns**.

The raw dataset uses `-200` to represent unavailable sensor measurements. These values were converted to proper missing values before analysis. No duplicate observations were found.

## 2. Per-Column Profiling

| column | logical_type | cardinality | missing_count | missing_percentage | high_missing_flag |
| --- | --- | --- | --- | --- | --- |
| Date | categorical/text | 391 | 0 | 0 | NO |
| Time | categorical/text | 24 | 0 | 0 | NO |
| CO(GT) | numeric_continuous | 96 | 1683 | 17.9900 | NO |
| PT08.S1(CO) | numeric_integer/count | 1041 | 366 | 3.9100 | NO |
| NMHC(GT) | numeric_integer/count | 429 | 8443 | 90.2300 | YES |
| C6H6(GT) | numeric_continuous | 407 | 366 | 3.9100 | NO |
| PT08.S2(NMHC) | numeric_integer/count | 1245 | 366 | 3.9100 | NO |
| NOx(GT) | numeric_integer/count | 925 | 1639 | 17.5200 | NO |
| PT08.S3(NOx) | numeric_integer/count | 1221 | 366 | 3.9100 | NO |
| NO2(GT) | numeric_integer/count | 283 | 1642 | 17.5500 | NO |
| PT08.S4(NO2) | numeric_integer/count | 1603 | 366 | 3.9100 | NO |
| PT08.S5(O3) | numeric_integer/count | 1743 | 366 | 3.9100 | NO |
| T | numeric_continuous | 436 | 366 | 3.9100 | NO |
| RH | numeric_continuous | 753 | 366 | 3.9100 | NO |
| AH | numeric_continuous | 6683 | 366 | 3.9100 | NO |
| datetime | datetime | 9357 | 0 | 0 | NO |
| hour | numeric_integer/count | 24 | 0 | 0 | NO |
| day_of_week | categorical | 7 | 0 | 0 | NO |
| month_name | categorical | 12 | 0 | 0 | NO |
| season | categorical | 4 | 0 | 0 | NO |
| time_of_day | categorical | 4 | 0 | 0 | NO |
| is_weekend | categorical | 2 | 0 | 0 | NO |

**Data-quality warning:** `NMHC(GT)` is missing **90.23%** of its observations and therefore requires special caution in any downstream modelling.

## 3. Distribution Analysis

| column | observed_count | missing_count | skewness | kurtosis | distribution_shape |
| --- | --- | --- | --- | --- | --- |
| CO(GT) | 7674 | 1683 | 1.3698 | 2.6678 | right-skewed |
| PT08.S1(CO) | 8991 | 366 | 0.7559 | 0.3351 | right-skewed |
| NMHC(GT) | 914 | 8443 | 1.5570 | 2.2703 | right-skewed |
| C6H6(GT) | 8991 | 366 | 1.3615 | 2.4887 | right-skewed |
| PT08.S2(NMHC) | 8991 | 366 | 0.5616 | 0.0632 | right-skewed |
| NOx(GT) | 7718 | 1639 | 1.7158 | 3.4021 | right-skewed |
| PT08.S3(NOx) | 8991 | 366 | 1.1017 | 2.6776 | right-skewed |
| NO2(GT) | 7715 | 1642 | 0.6217 | 0.4650 | right-skewed |
| PT08.S4(NO2) | 8991 | 366 | 0.2054 | 0.0780 | approximately normal/symmetric |
| PT08.S5(O3) | 8991 | 366 | 0.6279 | 0.0786 | right-skewed |
| T | 8991 | 366 | 0.3094 | -0.4563 | approximately normal/symmetric |
| RH | 8991 | 366 | -0.0379 | -0.8184 | approximately normal/symmetric |
| AH | 8991 | 366 | 0.2514 | -0.5601 | approximately normal/symmetric |
| hour | 9357 | 0 | 5.000e-04 | -1.2043 | approximately uniform |

Histograms with kernel density estimation (KDE) were generated for every numeric feature. KDE provides a smoothed view of the distribution shape.

### CO(GT)

![Distribution of CO(GT)](figures/distributions/CO_GT_distribution.png)

*Caption: CO(GT) is classified as right-skewed with skewness 1.3698.*

### PT08.S1(CO)

![Distribution of PT08.S1(CO)](figures/distributions/PT08_S1_CO_distribution.png)

*Caption: PT08.S1(CO) is classified as right-skewed with skewness 0.7559.*

### NMHC(GT)

![Distribution of NMHC(GT)](figures/distributions/NMHC_GT_distribution.png)

*Caption: NMHC(GT) is classified as right-skewed with skewness 1.5570.*

### C6H6(GT)

![Distribution of C6H6(GT)](figures/distributions/C6H6_GT_distribution.png)

*Caption: C6H6(GT) is classified as right-skewed with skewness 1.3615.*

### PT08.S2(NMHC)

![Distribution of PT08.S2(NMHC)](figures/distributions/PT08_S2_NMHC_distribution.png)

*Caption: PT08.S2(NMHC) is classified as right-skewed with skewness 0.5616.*

### NOx(GT)

![Distribution of NOx(GT)](figures/distributions/NOx_GT_distribution.png)

*Caption: NOx(GT) is classified as right-skewed with skewness 1.7158.*

### PT08.S3(NOx)

![Distribution of PT08.S3(NOx)](figures/distributions/PT08_S3_NOx_distribution.png)

*Caption: PT08.S3(NOx) is classified as right-skewed with skewness 1.1017.*

### NO2(GT)

![Distribution of NO2(GT)](figures/distributions/NO2_GT_distribution.png)

*Caption: NO2(GT) is classified as right-skewed with skewness 0.6217.*

### PT08.S4(NO2)

![Distribution of PT08.S4(NO2)](figures/distributions/PT08_S4_NO2_distribution.png)

*Caption: PT08.S4(NO2) is classified as approximately normal/symmetric with skewness 0.2054.*

### PT08.S5(O3)

![Distribution of PT08.S5(O3)](figures/distributions/PT08_S5_O3_distribution.png)

*Caption: PT08.S5(O3) is classified as right-skewed with skewness 0.6279.*

### T

![Distribution of T](figures/distributions/T_distribution.png)

*Caption: T is classified as approximately normal/symmetric with skewness 0.3094.*

### RH

![Distribution of RH](figures/distributions/RH_distribution.png)

*Caption: RH is classified as approximately normal/symmetric with skewness -0.0379.*

### AH

![Distribution of AH](figures/distributions/AH_distribution.png)

*Caption: AH is classified as approximately normal/symmetric with skewness 0.2514.*

### hour

![Distribution of hour](figures/distributions/hour_distribution.png)

*Caption: hour is classified as approximately uniform with skewness 0.0005.*

## 4. Transformation Comparison

| column | transformation | original_skewness | transformed_skewness | absolute_skew_reduction | improved_normality |
| --- | --- | --- | --- | --- | --- |
| CO(GT) | log1p | 1.3698 | 0.2246 | 1.1452 | YES |
| NMHC(GT) | log1p | 1.5570 | -0.1472 | 1.4098 | YES |
| C6H6(GT) | log1p | 1.3615 | -0.2332 | 1.1284 | YES |
| NOx(GT) | log1p | 1.7158 | -0.2681 | 1.4477 | YES |
| PT08.S3(NOx) | log1p | 1.1017 | 0.0265 | 1.0752 | YES |

The five strongly right-skewed variables all became substantially more symmetric after the `log1p` transformation. This is useful for statistical methods and model families that perform better when extreme skew is reduced.

## 5. Correlation Analysis

![Correlation Heatmap](figures/correlation_heatmap.png)

*Caption: Pearson correlation coefficients between all numeric features. Values closer to ±1 indicate stronger linear association.*

A total of **33 feature pairs** have an absolute Pearson correlation above 0.70.

The strongest relationship is between `C6H6(GT)` and `PT08.S2(NMHC)` (r = 0.9820), based on 96.09% of observations.

Correlation is treated as association rather than proof of causation. Pollutant concentrations, sensor responses, traffic patterns, meteorological conditions, and common emission sources can all create strong relationships.

### High-Correlation Pair Commentary

| feature_1 | feature_2 | r | pairwise_% | interpretation | discussion |
| --- | --- | --- | --- | --- | --- |
| C6H6(GT) | PT08.S2(NMHC) | 0.9820 | 96.0900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| CO(GT) | C6H6(GT) | 0.9311 | 78.4900 | Confounded/shared pollution sources | The pollutants may rise and fall together because of common emission sources, traffic, weather, or atmospheric conditions. Correlation alone does not show that one pollutant causes the other. |
| CO(GT) | PT08.S2(NMHC) | 0.9155 | 78.4900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| NMHC(GT) | C6H6(GT) | 0.9026 | 9.4800 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| PT08.S1(CO) | PT08.S5(O3) | 0.8993 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| PT08.S1(CO) | PT08.S2(NMHC) | 0.8930 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| CO(GT) | NMHC(GT) | 0.8897 | 9.5100 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| PT08.S1(CO) | C6H6(GT) | 0.8838 | 96.0900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| PT08.S2(NMHC) | PT08.S5(O3) | 0.8806 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| CO(GT) | PT08.S1(CO) | 0.8793 | 78.4900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| NMHC(GT) | PT08.S2(NMHC) | 0.8777 | 9.4800 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| C6H6(GT) | PT08.S5(O3) | 0.8657 | 96.0900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| CO(GT) | PT08.S5(O3) | 0.8542 | 78.4900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| NMHC(GT) | PT08.S4(NO2) | 0.8533 | 9.4800 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| NMHC(GT) | NOx(GT) | 0.8127 | 9.3700 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| PT08.S2(NMHC) | PT08.S3(NOx) | -0.7967 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| PT08.S3(NOx) | PT08.S5(O3) | -0.7966 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| CO(GT) | NOx(GT) | 0.7950 | 77.6000 | Confounded/shared pollution sources | The pollutants may rise and fall together because of common emission sources, traffic, weather, or atmospheric conditions. Correlation alone does not show that one pollutant causes the other. |
| PT08.S1(CO) | NMHC(GT) | 0.7907 | 9.4800 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| NOx(GT) | PT08.S5(O3) | 0.7870 | 79.0400 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| PT08.S2(NMHC) | PT08.S4(NO2) | 0.7773 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| PT08.S1(CO) | PT08.S3(NOx) | -0.7719 | 96.0900 | Confounded/shared sensor response | Both sensors observe the same surrounding air mixture and environmental conditions. Their association is likely driven by shared conditions rather than one sensor causing the other. |
| NMHC(GT) | PT08.S3(NOx) | -0.7711 | 9.4800 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| NMHC(GT) | PT08.S5(O3) | 0.7667 | 9.4800 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| C6H6(GT) | PT08.S4(NO2) | 0.7657 | 96.0900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| NOx(GT) | NO2(GT) | 0.7631 | 82.4500 | Confounded/shared pollution sources | The pollutants may rise and fall together because of common emission sources, traffic, weather, or atmospheric conditions. Correlation alone does not show that one pollutant causes the other. |
| C6H6(GT) | PT08.S3(NOx) | -0.7357 | 96.0900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| NMHC(GT) | NO2(GT) | 0.7312 | 9.3700 | Data-quality caution | The relationship is based on less than half of the dataset, mainly because of severe missingness. The coefficient may not represent the full time period and should not be interpreted causally. |
| C6H6(GT) | NOx(GT) | 0.7188 | 79.0400 | Confounded/shared pollution sources | The pollutants may rise and fall together because of common emission sources, traffic, weather, or atmospheric conditions. Correlation alone does not show that one pollutant causes the other. |
| PT08.S1(CO) | NOx(GT) | 0.7137 | 79.0400 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| NO2(GT) | PT08.S5(O3) | 0.7081 | 79.0100 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| PT08.S2(NMHC) | NOx(GT) | 0.7044 | 79.0400 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |
| CO(GT) | PT08.S3(NOx) | -0.7034 | 78.4900 | Measurement linkage / confounded | The sensor response and pollutant level are expected to co-vary because the sensor is responding to the surrounding gas mixture. Other pollutants and weather may also influence both measurements. |

## 6. Outlier Detection & Decisions

| column | observed_count | iqr_outliers | iqr_outlier_percentage | zscore_outliers | zscore_outlier_percentage | method_overlap | decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CO(GT) | 7674 | 215 | 2.8000 | 102 | 1.3300 | 102 | TRANSFORM |
| PT08.S1(CO) | 8991 | 118 | 1.3100 | 60 | 0.6700 | 60 | RETAIN |
| NMHC(GT) | 914 | 55 | 6.0200 | 12 | 1.3100 | 12 | TRANSFORM |
| C6H6(GT) | 8991 | 228 | 2.5400 | 118 | 1.3100 | 118 | TRANSFORM |
| PT08.S2(NMHC) | 8991 | 65 | 0.7200 | 37 | 0.4100 | 37 | RETAIN |
| NOx(GT) | 7718 | 435 | 5.6400 | 138 | 1.7900 | 138 | TRANSFORM |
| PT08.S3(NOx) | 8991 | 241 | 2.6800 | 109 | 1.2100 | 109 | TRANSFORM |
| NO2(GT) | 7715 | 107 | 1.3900 | 48 | 0.6200 | 48 | RETAIN |
| PT08.S4(NO2) | 8991 | 97 | 1.0800 | 38 | 0.4200 | 38 | RETAIN |
| PT08.S5(O3) | 8991 | 93 | 1.0300 | 37 | 0.4100 | 37 | RETAIN |
| T | 8991 | 3 | 0.0300 | 0 | 0 | 0 | RETAIN |
| RH | 8991 | 0 | 0 | 0 | 0 | 0 | RETAIN |
| AH | 8991 | 2 | 0.0200 | 0 | 0 | 0 | RETAIN |
| hour | 9357 | 0 | 0 | 0 | 0 | 0 | RETAIN |

Both the 1.5×IQR rule and |z| > 3 were applied to every numeric feature. No observations were silently removed or capped. Strongly skewed pollutant/sensor variables were marked for transformation where appropriate, while plausible environmental extremes were retained.

## 7. Missing-Value Strategy

`CO(GT)` was selected for the required imputation experiment because **17.99%** of its measurements are missing.

| strategy | missing_values_filled | observed_mean | imputed_mean | observed_median | imputed_median | observed_std | imputed_std | observed_skewness | imputed_skewness | ks_statistic | ks_p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Median | 1683 | 2.1527 | 1.8000 | 1.8000 | 1.8000 | 1.4533 | 0 | 1.3698 | -1.0009 | 0.4927 | 0 |
| Forward Fill | 1683 | 2.1527 | 1.7605 | 1.8000 | 1.2000 | 1.4533 | 1.5020 | 1.3698 | 1.6689 | 0.2235 | 0 |
| KNN | 1683 | 2.1527 | 2.4848 | 1.8000 | 2.2400 | 1.4533 | 1.3994 | 1.3698 | 0.8295 | 0.1354 | 0 |

### Artificial Holdout Validation

| strategy | holdout_count | mae | rmse | rmse_rank |
| --- | --- | --- | --- | --- |
| KNN | 767 | 0.5555 | 0.8673 | 1 |
| Forward Fill | 767 | 0.6096 | 0.9414 | 2 |
| Median | 767 | 1.1519 | 1.6161 | 3 |

**Selected strategy: KNN imputation.** It produced the lowest MAE and RMSE and the smallest KS statistic of the three approaches, while preserving substantially more distributional variation than median imputation.

### Imputation Comparison Plots

![Median Imputation](figures/imputation/CO_GT_Median_comparison.png)

*Caption: Observed CO values compared with values generated through median imputation.*

![Forward Fill](figures/imputation/CO_GT_Forward_Fill_comparison.png)

*Caption: Observed CO values compared with time-aware forward-filled values.*

![KNN Imputation](figures/imputation/CO_GT_KNN_comparison.png)

*Caption: Observed CO values compared with standardized five-neighbour KNN-imputed values.*

## 8. Statistical Hypothesis Tests

| ID | Test | Statistic | p-value | Effect size | Decision | Domain conclusion |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | Welch independent-samples t-test on log1p(CO(GT)) | 21.0447 | 2.110e-94 | Cohen's d = 0.483 (small) | Reject H0 | Weekday and weekend CO concentrations show a statistically significant difference. Descriptively, weekday CO is higher than weekend CO. |
| H2 | One-way ANOVA on log1p(NOx(GT)) | 1060.3074 | < 1e-300 | Eta-squared = 0.292 (large) | Reject H0 | NOx concentrations differ significantly across seasons. Descriptively, Autumn and Winter show the highest NOx levels, while Summer shows the lowest. |

The weekday/weekend CO comparison rejects the null hypothesis and shows higher CO on weekdays. The seasonal NOx analysis also rejects the null hypothesis and shows a large seasonal effect, with Autumn and Winter displaying the highest average NOx concentrations.

Detailed H0/H1 statements and test justifications are available in `hypothesis_test_report.md`.

## 9. Key Data-Quality Risks

- `NMHC(GT)` has 90.23% missingness, making relationships involving that feature substantially less reliable.
- CO, NOx, and NO2 each contain roughly 17–18% missing observations.
- Extreme pollution values may represent genuine events and should not automatically be deleted.
- The observations are hourly, so temporal dependence should be considered before predictive modelling or random train/test splitting.

## 10. Stakeholder Insight Narrative

This analysis examined 9,357 hourly air-quality observations collected over approximately one year. The dataset contains measurements of pollutants such as carbon monoxide (CO), nitrogen oxides (NOx), and nitrogen dioxide (NO2), together with readings from several air-quality sensors and environmental variables such as temperature, relative humidity, and absolute humidity. Before analysis, structural issues in the raw file were removed and the dataset's `-200` missing-value marker was converted into proper missing values. No duplicate observations were found.

The overall data quality is usable, but missing information is an important concern. The `NMHC(GT)` variable is missing 90.23% of its observations, making it unreliable for most downstream analysis without very strong assumptions. CO is missing 17.99% of observations, while NOx and NO2 each have about 17.5% missingness. Three methods were compared for filling missing CO values: median imputation, time-based forward filling, and K-nearest-neighbour (KNN) imputation. KNN performed best, producing the lowest validation error (RMSE 0.8673 and MAE 0.5555) while preserving the observed distribution better than the other approaches.

One important finding is that CO levels differ between weekdays and weekends. Average weekday CO was 2.3593 compared with 1.6546 on weekends. Statistical testing confirmed that this difference was highly significant, with a Cohen's d of 0.483, indicating a small-to-moderate practical effect. This pattern may be consistent with changes in human activity such as commuting or traffic, although the dataset alone cannot establish the cause.

A second major finding is the strong seasonal pattern in NOx. Average NOx was approximately 359 in both autumn and winter, compared with 190 in spring and only 111 in summer. The seasonal effect was statistically significant and large, with an eta-squared value of 0.292. This means season accounts for a substantial proportion of the variation in transformed NOx measurements. Weather conditions, emissions patterns, and atmospheric behaviour could all contribute to this relationship.

The third finding is the presence of many strong relationships between pollutant and sensor measurements. Thirty-three numeric feature pairs had an absolute Pearson correlation above 0.70. The strongest was between `C6H6(GT)` and `PT08.S2(NMHC)`, with a correlation of 0.982 based on more than 96% of observations. However, correlations involving `NMHC(GT)` require caution because they are often based on less than 10% of the full dataset.

Before using this dataset for predictive modelling, missingness is the most important data-quality risk. Extreme pollutant values should also not be removed automatically, because they may represent genuine pollution events rather than errors. In addition, the observations are hourly and therefore may be related across time. Any future modelling should account for this temporal structure and avoid treating every observation as completely independent.

## 11. Reproducibility

The complete analysis can be reproduced from the raw dataset with:

```bash
python run_pipeline.py
```
