# DataPulse — Hypothesis Test Results

Significance level: α = 0.05

## H1 — Does CO(GT) differ between weekdays and weekends?

**H0:** Mean CO concentration is the same on weekdays and weekends.

**H1:** Mean CO concentration differs between weekdays and weekends.

**Test:** Welch independent-samples t-test on log1p(CO(GT))

**Why this test:** There are two independent groups. CO(GT) was strongly right-skewed, so log1p transformation was used before testing. Welch's test avoids assuming equal variances.

**Test statistic:** 21.0447

**p-value:** 2.110e-94

**Effect size:** Cohen's d = 0.483 (small)

**Decision:** Reject H0 at α = 0.05

**Interpretation:** Weekday and weekend CO concentrations show a statistically significant difference. Descriptively, weekday CO is higher than weekend CO.

## H2 — Does NOx(GT) differ across seasons?

**H0:** Mean NOx concentration is equal across Autumn, Spring, Summer, and Winter.

**H1:** At least one season has a different mean NOx concentration.

**Test:** One-way ANOVA on log1p(NOx(GT))

**Why this test:** There are four seasonal groups. NOx(GT) was strongly right-skewed, and the earlier log1p transformation substantially improved symmetry, making ANOVA more appropriate.

**Test statistic:** 1060.3074

**p-value:** < 1e-300

**Effect size:** Eta-squared = 0.292 (large)

**Decision:** Reject H0 at α = 0.05

**Interpretation:** NOx concentrations differ significantly across seasons. Descriptively, Autumn and Winter show the highest NOx levels, while Summer shows the lowest.
