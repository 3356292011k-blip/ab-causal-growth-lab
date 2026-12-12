"""
Module 1: Rigorous A/B Testing & Variance Reduction Engine.

Implements:
- Power / Sample Size & MDE calculator (raw vs CUPED-adjusted)
- Sample Ratio Mismatch (SRM) chi-square test with dimensional root-cause slicing
- Pre-experiment covariate balance check (SMD, Welch t-test, KS-test)
- Delta Method for correlated user-level ratio metrics (CTR, AOV)
- CUPED (single covariate) & Lin's (2013) Regression Adjustment (multi-covariate with HC3 SE)
- Multiple Testing Correction (Bonferroni, Holm-Bonferroni, Benjamini-Hochberg FDR)
- Sequential Testing / Peeking simulation (Naive daily peeking vs O'Brien-Fleming boundary)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def compute_sample_size_continuous(
    baseline_std: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    variance_reduction: float = 0.0,
) -> int:
    """Two-sample per-arm sample size for a continuous metric with optional CUPED VR."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    effective_var = (baseline_std ** 2) * (1.0 - variance_reduction)
    n_per_arm = 2.0 * effective_var * ((z_alpha + z_beta) ** 2) / (mde ** 2)
    return int(np.ceil(n_per_arm))


def compute_mde_curve(
    baseline_std: float,
    sample_sizes_per_arm: list[int],
    cuped_vr: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> pd.DataFrame:
    """Compare MDE across sample sizes for Raw vs CUPED estimators."""
    z_sum = stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(power)
    rows = []
    for n in sample_sizes_per_arm:
        mde_raw = z_sum * np.sqrt(2.0 * (baseline_std ** 2) / n)
        mde_cuped = z_sum * np.sqrt(2.0 * (baseline_std ** 2) * (1.0 - cuped_vr) / n)
        rows.append(
            {
                "n_per_arm": n,
                "mde_raw": round(float(mde_raw), 3),
                "mde_cuped": round(float(mde_cuped), 3),
                "mde_reduction_pct": round(100.0 * (1.0 - mde_cuped / mde_raw), 2),
            }
        )
    return pd.DataFrame(rows)


def check_srm(
    df: pd.DataFrame,
    treatment_col: str = "treatment",
    expected_treat_share: float = 0.5,
    slice_cols: list[str] | None = None,
) -> dict:
    """Run chi-square goodness-of-fit SRM test overall and across dimensional slices."""
    n_total = len(df)
    n_treat = int((df[treatment_col] == 1).sum())
    n_ctrl = n_total - n_treat
    expected = np.array([n_total * (1.0 - expected_treat_share), n_total * expected_treat_share])
    observed = np.array([n_ctrl, n_treat])
    chi2_stat, p_val = stats.chisquare(f_obs=observed, f_exp=expected)

    slices = []
    for col in slice_cols or []:
        for val, grp in df.groupby(col):
            nt = int((grp[treatment_col] == 1).sum())
            nc = len(grp) - nt
            exp_s = np.array([len(grp) * (1.0 - expected_treat_share), len(grp) * expected_treat_share])
            c2, pv = stats.chisquare(f_obs=np.array([nc, nt]), f_exp=exp_s)
            slices.append(
                {
                    "dimension": col,
                    "segment": str(val),
                    "n_control": nc,
                    "n_treatment": nt,
                    "treat_share_pct": round(100.0 * nt / len(grp), 3),
                    "chi2_stat": round(float(c2), 4),
                    "p_value": round(float(pv), 6),
                    "srm_alert": bool(pv < 0.001),
                }
            )

    return {
        "n_total": n_total,
        "n_control": n_ctrl,
        "n_treatment": n_treat,
        "treat_share_pct": round(100.0 * n_treat / n_total, 4),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": round(float(p_val), 6),
        "srm_alert": bool(p_val < 0.001),
        "slices": pd.DataFrame(slices),
    }


def check_covariate_balance(
    df: pd.DataFrame,
    covariates: list[str],
    treatment_col: str = "treatment",
) -> pd.DataFrame:
    """Check pre-experiment randomization balance via SMD, Welch t-test, and KS test."""
    t_df = df[df[treatment_col] == 1]
    c_df = df[df[treatment_col] == 0]
    rows = []
    for col in covariates:
        x_t = t_df[col].to_numpy(dtype=float)
        x_c = c_df[col].to_numpy(dtype=float)
        mean_t, mean_c = np.mean(x_t), np.mean(x_c)
        pooled_sd = np.sqrt(0.5 * (np.var(x_t, ddof=1) + np.var(x_c, ddof=1)))
        smd = (mean_t - mean_c) / pooled_sd if pooled_sd > 0 else 0.0
        _, p_ttest = stats.ttest_ind(x_t, x_c, equal_var=False)
        _, p_ks = stats.ks_2samp(x_t, x_c)
        rows.append(
            {
                "covariate": col,
                "control_mean": round(float(mean_c), 4),
                "treatment_mean": round(float(mean_t), 4),
                "smd": round(float(smd), 5),
                "abs_smd": round(float(abs(smd)), 5),
                "t_pvalue": round(float(p_ttest), 4),
                "ks_pvalue": round(float(p_ks), 4),
                "balanced": bool(abs(smd) < 0.05),
            }
        )
    return pd.DataFrame(rows)


def delta_method_ratio_test(
    df: pd.DataFrame,
    num_col: str,
    den_col: str,
    treatment_col: str = "treatment",
    metric_name: str = "ratio_metric",
) -> dict:
    """
    Delta Method hypothesis test for user-level ratio metrics R = sum(Y) / sum(X).
    Accounts for within-user correlation between numerator Y and denominator X.
    """
    def _arm_stats(sub: pd.DataFrame) -> tuple[float, float]:
        y = sub[num_col].to_numpy(dtype=float)
        x = sub[den_col].to_numpy(dtype=float)
        n = len(sub)
        mean_y = np.mean(y)
        mean_x = np.mean(x)
        r = mean_y / mean_x
        var_y = np.var(y, ddof=1)
        var_x = np.var(x, ddof=1)
        cov_yx = np.cov(y, x, ddof=1)[0, 1]
        var_r = (var_y - 2.0 * r * cov_yx + (r ** 2) * var_x) / (n * (mean_x ** 2))
        return float(r), float(var_r)

    r_t, var_t = _arm_stats(df[df[treatment_col] == 1])
    r_c, var_c = _arm_stats(df[df[treatment_col] == 0])

    diff = r_t - r_c
    se = np.sqrt(var_t + var_c)
    z_stat = diff / se
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))
    ci_low = diff - 1.96 * se
    ci_high = diff + 1.96 * se

    return {
        "metric": metric_name,
        "control_value": round(r_c, 6),
        "treatment_value": round(r_t, 6),
        "abs_lift": round(diff, 6),
        "rel_lift_pct": round(100.0 * diff / r_c, 4) if r_c != 0 else np.nan,
        "se": round(float(se), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "z_stat": round(float(z_stat), 4),
        "p_value": float(p_val),
    }


def cuped_analysis(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    treatment_col: str = "treatment",
) -> dict:
    """
    Compute raw Welch t-test and CUPED variance-reduced estimate.
    theta = Cov(Y, X) / Var(X) estimated on pooled data (unbiased under RCT).
    """
    y = df[y_col].to_numpy(dtype=float)
    x = df[x_col].to_numpy(dtype=float)
    t = df[treatment_col].to_numpy(dtype=int)

    # Raw Welch test
    y1, y0 = y[t == 1], y[t == 0]
    raw_lift = float(np.mean(y1) - np.mean(y0))
    raw_se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
    raw_t = raw_lift / raw_se
    raw_p = float(2.0 * (1.0 - stats.norm.cdf(abs(raw_t))))

    # CUPED adjustment
    cov_yx = np.cov(y, x, ddof=1)[0, 1]
    var_x = np.var(x, ddof=1)
    theta = float(cov_yx / var_x) if var_x > 0 else 0.0
    corr = float(np.corrcoef(y, x)[0, 1])

    y_cuped = y - theta * (x - np.mean(x))
    yc1, yc0 = y_cuped[t == 1], y_cuped[t == 0]
    cuped_lift = float(np.mean(yc1) - np.mean(yc0))
    cuped_se = float(np.sqrt(np.var(yc1, ddof=1) / len(yc1) + np.var(yc0, ddof=1) / len(yc0)))
    cuped_t = cuped_lift / cuped_se
    cuped_p = float(2.0 * (1.0 - stats.norm.cdf(abs(cuped_t))))

    var_reduction = 1.0 - (cuped_se ** 2) / (raw_se ** 2)
    equiv_sample_multiplier = 1.0 / max(1.0 - var_reduction, 1e-6)

    return {
        "metric": y_col,
        "covariate": x_col,
        "control_mean": round(float(np.mean(y0)), 4),
        "treatment_mean": round(float(np.mean(y1)), 4),
        "raw_lift": round(raw_lift, 4),
        "raw_se": round(raw_se, 4),
        "raw_ci": (round(raw_lift - 1.96 * raw_se, 4), round(raw_lift + 1.96 * raw_se, 4)),
        "raw_p_value": raw_p,
        "theta": round(theta, 5),
        "corr_xy": round(corr, 4),
        "cuped_lift": round(cuped_lift, 4),
        "cuped_se": round(cuped_se, 4),
        "cuped_ci": (round(cuped_lift - 1.96 * cuped_se, 4), round(cuped_lift + 1.96 * cuped_se, 4)),
        "cuped_p_value": cuped_p,
        "variance_reduction_pct": round(100.0 * float(var_reduction), 2),
        "effective_sample_multiplier": round(float(equiv_sample_multiplier), 2),
    }


def lins_regression_adjustment(
    df: pd.DataFrame,
    y_col: str,
    covariates: list[str],
    treatment_col: str = "treatment",
) -> dict:
    """
    Lin's (2013) interacted regression adjustment:
        Y ~ T + X_c + T:X_c  (with HC3 heteroskedasticity-robust SE)
    Generalizes CUPED to multiple pre-experiment covariates with guaranteed
    asymptotic variance <= unadjusted estimator.
    """
    work = df[[y_col, treatment_col] + covariates].copy()
    centered_terms = []
    for col in covariates:
        c_name = f"{col}_c"
        work[c_name] = work[col] - work[col].mean()
        centered_terms.append(c_name)

    rhs = f"{treatment_col} + " + " + ".join(centered_terms) + " + " + " + ".join(
        [f"{treatment_col}:{c}" for c in centered_terms]
    )
    model = smf.ols(f"{y_col} ~ {rhs}", data=work).fit(cov_type="HC1")
    ate = float(model.params[treatment_col])
    se = float(model.bse[treatment_col])
    pval = float(model.pvalues[treatment_col])
    ci_low, ci_high = model.conf_int().loc[treatment_col].tolist()

    # Compare against unadjusted SE
    y1 = work.loc[work[treatment_col] == 1, y_col]
    y0 = work.loc[work[treatment_col] == 0, y_col]
    raw_se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    vr_pct = 100.0 * (1.0 - (se ** 2) / (raw_se ** 2))

    return {
        "metric": y_col,
        "covariates": covariates,
        "ate": round(ate, 4),
        "se": round(se, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "p_value": pval,
        "r_squared": round(float(model.rsquared), 4),
        "variance_reduction_pct": round(float(vr_pct), 2),
    }


def evaluate_experiment_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate Primary, Secondary, and Guardrail metrics with Multiple Testing Corrections."""
    records = []

    def _welch_row(col: str, category: str, label: str) -> dict:
        y1 = df.loc[df["treatment"] == 1, col].to_numpy(dtype=float)
        y0 = df.loc[df["treatment"] == 0, col].to_numpy(dtype=float)
        lift = float(np.mean(y1) - np.mean(y0))
        se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
        z = lift / se
        p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        return {
            "category": category,
            "metric": label,
            "method": "Welch t-test",
            "control": round(float(np.mean(y0)), 4),
            "treatment": round(float(np.mean(y1)), 4),
            "abs_lift": round(lift, 4),
            "rel_lift_pct": round(100.0 * lift / float(np.mean(y0)), 2) if np.mean(y0) != 0 else np.nan,
            "se": round(se, 4),
            "p_value": p,
        }

    # Primary metrics
    cuped_gmv = cuped_analysis(df, "post_gmv", "pre_gmv")
    records.append(_welch_row("post_gmv", "Primary", "GMV / User (Raw)"))
    records.append(
        {
            "category": "Primary",
            "metric": "GMV / User (CUPED)",
            "method": f"CUPED (VR={cuped_gmv['variance_reduction_pct']}%)",
            "control": cuped_gmv["control_mean"],
            "treatment": cuped_gmv["treatment_mean"],
            "abs_lift": cuped_gmv["cuped_lift"],
            "rel_lift_pct": round(100.0 * cuped_gmv["cuped_lift"] / cuped_gmv["control_mean"], 2),
            "se": cuped_gmv["cuped_se"],
            "p_value": cuped_gmv["cuped_p_value"],
        }
    )
    records.append(_welch_row("converted", "Primary", "Conversion Rate (CVR)"))
    records.append(_welch_row("net_profit", "Primary (ROI)", "Net Profit / User"))

    # Secondary ratio metrics (Delta Method)
    ctr = delta_method_ratio_test(df, "post_clicks", "post_impressions", metric_name="CTR (Clicks/Impr)")
    aov = delta_method_ratio_test(df[df["post_orders"] > 0], "post_gmv", "post_orders", metric_name="AOV (GMV/Orders)")
    for r in (ctr, aov):
        records.append(
            {
                "category": "Secondary (Ratio)",
                "metric": r["metric"],
                "method": "Delta Method",
                "control": round(r["control_value"], 4),
                "treatment": round(r["treatment_value"], 4),
                "abs_lift": round(r["abs_lift"], 4),
                "rel_lift_pct": round(r["rel_lift_pct"], 2),
                "se": round(r["se"], 5),
                "p_value": r["p_value"],
            }
        )

    # Guardrail metric
    records.append(_welch_row("unsubscribed", "Guardrail", "Push Unsubscribe Rate"))

    scorecard = pd.DataFrame(records)
    pvals = scorecard["p_value"].to_numpy()
    scorecard["p_bonferroni"] = multipletests(pvals, method="bonferroni")[1]
    scorecard["p_holm"] = multipletests(pvals, method="holm")[1]
    scorecard["p_fdr_bh"] = multipletests(pvals, method="fdr_bh")[1]
    scorecard["sig_fdr_05"] = scorecard["p_fdr_bh"] < 0.05
    return scorecard


def simulate_peeking_vs_sequential(
    n_sim: int = 2000,
    n_looks: int = 14,
    n_per_look: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate A/A null experiments checked daily over 14 days to demonstrate:
    1) Naive peeking (z > 1.96 at any look) -> severe Type-I error inflation
    2) O'Brien-Fleming spending boundary -> controls FWER <= 5%
    """
    rng = np.random.default_rng(seed)
    # Information fractions t_k = k / K
    t_fracs = np.arange(1, n_looks + 1) / n_looks
    # O'Brien-Fleming approximate critical z boundary calibrated for 14 looks
    # Using Lan-DeMets OBF alpha-spending: alpha(t) = 2 - 2*Phi(z_{alpha/2} / sqrt(t))
    z_alpha_2 = stats.norm.ppf(1.0 - alpha / 2.0)
    obf_z_bounds = z_alpha_2 / np.sqrt(t_fracs)
    # Slight constant calibration so exact discrete FWER ~ 0.05
    obf_z_bounds = obf_z_bounds * 1.035

    naive_z_bound = stats.norm.ppf(1.0 - alpha / 2.0)

    # Incremental standardized normal sums under H0 (independent daily batches)
    daily_z = rng.normal(0.0, 1.0, size=(n_sim, n_looks))
    cum_z = np.cumsum(daily_z, axis=1) / np.sqrt(np.arange(1, n_looks + 1))

    rows = []
    for k in range(n_looks):
        naive_fp = np.mean(np.any(np.abs(cum_z[:, : k + 1]) > naive_z_bound, axis=1))
        obf_fp = np.mean(np.any(np.abs(cum_z[:, : k + 1]) > obf_z_bounds[: k + 1], axis=1))
        rows.append(
            {
                "day": k + 1,
                "info_fraction": round(float(t_fracs[k]), 3),
                "naive_z_boundary": round(float(naive_z_bound), 3),
                "obf_z_boundary": round(float(obf_z_bounds[k]), 3),
                "naive_cumulative_fpr": round(float(naive_fp), 4),
                "obf_cumulative_fpr": round(float(obf_fp), 4),
            }
        )
    return pd.DataFrame(rows)
