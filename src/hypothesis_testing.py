
"""
Part A - Task 8: Hypothesis Testing
CAPSTONE_09: Zomato Order Intelligence Platform

Statistical tests, assumption checks, effect sizes,
confidence intervals and reproducible CSV reports.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "orders_train_merged.csv"
REPORT_DIR = ROOT / "reports"

ALPHA = 0.05
RANDOM_STATE = 42
MAX_SHAPIRO_SAMPLE = 5000


def decision(p_value):
    """Return the statistical hypothesis decision."""
    if p_value < ALPHA:
        return "Reject H0"
    return "Fail to reject H0"


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 2. Load training dataset
    # ========================================================

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "weather",
        "delivery_time_min",
        "order_value_inr",
        "promo_used",
        "cancelled",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    print("=" * 65)
    print("PART A - TASK 8: HYPOTHESIS TESTING")
    print("=" * 65)
    print("Training dataset shape:", df.shape)
    print("Significance level:", ALPHA)

    clear = df.loc[
        df["weather"] == "clear", "delivery_time_min"
    ].dropna()

    rain = df.loc[
        df["weather"] == "rain", "delivery_time_min"
    ].dropna()

    heavy = df.loc[
        df["weather"] == "heavy_rain", "delivery_time_min"
    ].dropna()

    no_promo = df.loc[
        df["promo_used"] == 0, "order_value_inr"
    ].dropna()

    promo = df.loc[
        df["promo_used"] == 1, "order_value_inr"
    ].dropna()

    results = []
    assumptions = []
    effect_sizes = []
    posthoc_results = []

    # ========================================================
    # 3. Shapiro-Wilk normality tests
    # ========================================================

    normality_groups = {
        "Delivery time - overall": df["delivery_time_min"],
        "Order value - overall": df["order_value_inr"],
        "Delivery time - clear": clear,
        "Delivery time - rain": rain,
        "Delivery time - heavy rain": heavy,
        "Order value - no promotion": no_promo,
        "Order value - promotion": promo,
    }

    for name, values in normality_groups.items():

        values = values.dropna()

        sample = values.sample(
            n=min(len(values), MAX_SHAPIRO_SAMPLE),
            random_state=RANDOM_STATE,
        )

        result = stats.shapiro(sample)

        assumptions.append({
            "test": "Shapiro-Wilk",
            "variable_or_group": name,
            "total_observations": len(values),
            "sample_size": len(sample),
            "statistic": result.statistic,
            "p_value": result.pvalue,
            "decision": decision(result.pvalue),
            "interpretation": (
                "Evidence of non-normality"
                if result.pvalue < ALPHA
                else "Normality not rejected"
            ),
        })

    # ========================================================
    # 4. Levene's variance tests
    # ========================================================

    variance_groups = [
        (
            "Delivery time - clear vs heavy rain",
            [clear, heavy],
        ),
        (
            "Delivery time - all weather groups",
            [clear, rain, heavy],
        ),
        (
            "Order value - promotion groups",
            [no_promo, promo],
        ),
    ]

    for name, groups in variance_groups:

        result = stats.levene(*groups, center="median")
        n = sum(len(group) for group in groups)

        assumptions.append({
            "test": "Levene",
            "variable_or_group": name,
            "total_observations": n,
            "sample_size": n,
            "statistic": result.statistic,
            "p_value": result.pvalue,
            "decision": decision(result.pvalue),
            "interpretation": (
                "Evidence of unequal variances"
                if result.pvalue < ALPHA
                else "Equal variances not rejected"
            ),
        })

    # ========================================================
    # 5. Welch's independent samples t-test
    # ========================================================

    welch = stats.ttest_ind(
        heavy,
        clear,
        equal_var=False,
        alternative="two-sided",
    )

    mean_difference = heavy.mean() - clear.mean()

    ci = welch.confidence_interval(
        confidence_level=0.95
    )

    results.append({
        "test": "Welch t-test",
        "comparison": "Heavy rain vs clear delivery time",
        "statistic": welch.statistic,
        "p_value": welch.pvalue,
        "degrees_of_freedom": welch.df,
        "observations": len(heavy) + len(clear),
        "decision": decision(welch.pvalue),
    })

    # Cohen's d and Hedges' g

    n1 = len(heavy)
    n2 = len(clear)

    pooled_sd = np.sqrt(
        (
            (n1 - 1) * heavy.var(ddof=1)
            + (n2 - 1) * clear.var(ddof=1)
        )
        / (n1 + n2 - 2)
    )

    cohen_d = mean_difference / pooled_sd

    hedges_g = cohen_d * (
        1 - 3 / (4 * (n1 + n2) - 9)
    )

    effect_sizes.extend([
        {
            "test": "Welch t-test",
            "measure": "Mean difference (minutes)",
            "value": mean_difference,
        },
        {
            "test": "Welch t-test",
            "measure": "Pooled standard deviation",
            "value": pooled_sd,
        },
        {
            "test": "Welch t-test",
            "measure": "Cohen d",
            "value": cohen_d,
        },
        {
            "test": "Welch t-test",
            "measure": "Hedges g",
            "value": hedges_g,
        },
        {
            "test": "Welch t-test",
            "measure": "Mean difference 95% CI lower",
            "value": ci.low,
        },
        {
            "test": "Welch t-test",
            "measure": "Mean difference 95% CI upper",
            "value": ci.high,
        },
    ])

    # ========================================================
    # 6. One-way ANOVA
    # ========================================================

    groups = [clear, rain, heavy]

    anova = stats.f_oneway(*groups)

    n = sum(len(group) for group in groups)
    k = len(groups)

    results.append({
        "test": "One-way ANOVA",
        "comparison": "Delivery time across weather groups",
        "statistic": anova.statistic,
        "p_value": anova.pvalue,
        "degrees_of_freedom": f"{k - 1}, {n - k}",
        "observations": n,
        "decision": decision(anova.pvalue),
    })

    # ANOVA effect sizes

    all_values = np.concatenate(groups)
    grand_mean = all_values.mean()

    ss_between = sum(
        len(group) * (group.mean() - grand_mean) ** 2
        for group in groups
    )

    ss_within = sum(
        ((group - group.mean()) ** 2).sum()
        for group in groups
    )

    ss_total = ss_between + ss_within

    ms_within = ss_within / (n - k)

    eta_squared = ss_between / ss_total

    omega_squared = (
        ss_between - (k - 1) * ms_within
    ) / (ss_total + ms_within)

    cohen_f = np.sqrt(
        eta_squared / (1 - eta_squared)
    )

    effect_sizes.extend([
        {
            "test": "One-way ANOVA",
            "measure": "Eta squared",
            "value": eta_squared,
        },
        {
            "test": "One-way ANOVA",
            "measure": "Omega squared",
            "value": omega_squared,
        },
        {
            "test": "One-way ANOVA",
            "measure": "Cohen f",
            "value": cohen_f,
        },
        {
            "test": "One-way ANOVA",
            "measure": "Explained variance (%)",
            "value": eta_squared * 100,
        },
    ])

    # ========================================================
    # 7. Tukey HSD post-hoc comparisons
    # ========================================================

    weather_names = ["clear", "rain", "heavy_rain"]

    tukey = stats.tukey_hsd(*groups)

    tukey_ci = tukey.confidence_interval(
        confidence_level=0.95
    )

    for i, j in combinations(range(k), 2):

        p_value = tukey.pvalue[i, j]

        posthoc_results.append({
            "test": "Tukey HSD",
            "group_1": weather_names[i],
            "group_2": weather_names[j],
            "mean_difference": tukey.statistic[i, j],
            "p_value": p_value,
            "ci_lower": tukey_ci.low[i, j],
            "ci_upper": tukey_ci.high[i, j],
            "decision": decision(p_value),
        })

    # ========================================================
    # 8. Chi-square test of independence
    # ========================================================

    contingency = pd.crosstab(
        df["weather"],
        df["cancelled"],
    )

    chi2, p_value, dof, expected = (
        stats.chi2_contingency(contingency)
    )

    n_chi = contingency.to_numpy().sum()

    rows, cols = contingency.shape

    cramers_v = np.sqrt(
        chi2 / (n_chi * min(rows - 1, cols - 1))
    )

    results.append({
        "test": "Chi-square independence",
        "comparison": "Weather vs order cancellation",
        "statistic": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,
        "observations": n_chi,
        "decision": decision(p_value),
    })

    assumptions.append({
        "test": "Chi-square expected frequency",
        "variable_or_group": "Weather vs cancellation",
        "total_observations": n_chi,
        "sample_size": n_chi,
        "statistic": expected.min(),
        "p_value": np.nan,
        "decision": (
            "Satisfied"
            if expected.min() >= 5
            else "Not satisfied"
        ),
        "interpretation": "Minimum expected frequency",
    })

    effect_sizes.append({
        "test": "Chi-square independence",
        "measure": "Cramers V",
        "value": cramers_v,
    })

    # ========================================================
    # 9. Mann-Whitney U test
    # ========================================================

    mann_whitney = stats.mannwhitneyu(
        promo,
        no_promo,
        alternative="two-sided",
        method="asymptotic",
    )

    median_difference = (
        promo.median() - no_promo.median()
    )

    rank_biserial = (
        2 * mann_whitney.statistic
        / (len(promo) * len(no_promo))
        - 1
    )

    results.append({
        "test": "Mann-Whitney U",
        "comparison": "Promotion vs no promotion order value",
        "statistic": mann_whitney.statistic,
        "p_value": mann_whitney.pvalue,
        "degrees_of_freedom": np.nan,
        "observations": len(promo) + len(no_promo),
        "decision": decision(mann_whitney.pvalue),
    })

    effect_sizes.extend([
        {
            "test": "Mann-Whitney U",
            "measure": "Median difference (INR)",
            "value": median_difference,
        },
        {
            "test": "Mann-Whitney U",
            "measure": "Rank-biserial correlation",
            "value": rank_biserial,
        },
    ])

    # ========================================================
    # 10. Group descriptive statistics
    # ========================================================

    weather_summary = (
        df.groupby("weather")["delivery_time_min"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )

    promotion_summary = (
        df.groupby("promo_used")["order_value_inr"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )

    cancellation_summary = contingency.copy()

    cancellation_summary.columns = [
        f"cancelled_{col}"
        for col in cancellation_summary.columns
    ]

    cancellation_summary["total"] = (
        cancellation_summary.sum(axis=1)
    )

    cancellation_summary["cancellation_rate_pct"] = (
        cancellation_summary["cancelled_1"]
        / cancellation_summary["total"]
        * 100
    )

    cancellation_summary = (
        cancellation_summary.reset_index()
    )

    expected_summary = pd.DataFrame(
        expected,
        index=contingency.index,
        columns=[
            f"expected_cancelled_{col}"
            for col in contingency.columns
        ],
    ).reset_index()

    # ========================================================
    # 11. Export CSV reports
    # ========================================================

    reports = {
        "hypothesis_test_results.csv":
            pd.DataFrame(results),

        "hypothesis_assumption_checks.csv":
            pd.DataFrame(assumptions),

        "hypothesis_effect_sizes.csv":
            pd.DataFrame(effect_sizes),

        "hypothesis_tukey_posthoc.csv":
            pd.DataFrame(posthoc_results),

        "hypothesis_weather_summary.csv":
            weather_summary,

        "hypothesis_promotion_summary.csv":
            promotion_summary,

        "hypothesis_cancellation_summary.csv":
            cancellation_summary,

        "hypothesis_chi_square_expected.csv":
            expected_summary,
    }

    print("\nGENERATED REPORTS")
    print("-" * 65)

    for filename, report in reports.items():

        output_path = REPORT_DIR / filename

        report.to_csv(output_path, index=False)

        print(f"Saved: reports/{filename}")

    # ========================================================
    # 12. Display results
    # ========================================================

    print("\nHYPOTHESIS TEST RESULTS")
    print("-" * 65)
    print(pd.DataFrame(results).to_string(index=False))

    print("\nEFFECT SIZE RESULTS")
    print("-" * 65)
    print(pd.DataFrame(effect_sizes).to_string(index=False))

    print("\nTUKEY HSD RESULTS")
    print("-" * 65)
    print(pd.DataFrame(posthoc_results).to_string(index=False))

    print("\nCANCELLATION SUMMARY")
    print("-" * 65)
    print(cancellation_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("TASK 8 HYPOTHESIS TESTING COMPLETED")
    print(f"Total CSV reports generated: {len(reports)}")
    print("=" * 65)


if __name__ == "__main__":
    main()

