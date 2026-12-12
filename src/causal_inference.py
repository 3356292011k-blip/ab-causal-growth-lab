"""
Module 2: Observational Causal Inference & Quasi-Experimental Econometrics.

Implements:
Part A — Cross-Sectional Observational Study (VIP Free-Shipping + Voucher Opt-in):
  1. Naive Difference-in-Means (confounded benchmark)
  2. Propensity Score Estimation (Logistic Regression) + Overlap diagnostics
  3. 1:1 Nearest-Neighbor Propensity Score Matching (PSM) on logit(e(X)) with 0.2*SD caliper
     + Covariate Balance Love Plot table (Before vs After SMD)
  4. Stabilized Inverse Probability Weighting (IPW / Hajek) with Bootstrap 95% CI
  5. Augmented IPW (AIPW / Doubly Robust Estimator) with cross-fitting + Analytic Influence-Function SE

Part B — Panel Quasi-Experiment (Regional Instant-Delivery Subsidy Rollout):
  1. Two-Way Fixed Effects (TWFE) Difference-in-Differences with City-Clustered Robust SE
  2. Dynamic Event Study (Parallel Trends leads & dynamic post-treatment lags with 95% CI)
  3. In-Time Placebo Test & Randomized Treatment Permutation Placebo Test (200 permutations)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf


def _build_obs_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    work = df.copy()
    work["log_pre_gmv"] = np.log1p(work["pre_gmv"])
    work["is_ios"] = (work["device_os"] == "iOS").astype(float)
    work["tier_1"] = (work["city_tier"] == 1).astype(float)
    work["tier_3"] = (work["city_tier"] == 3).astype(float)
    feature_cols = [
        "log_pre_gmv",
        "pre_gmv",
        "pre_active_days",
        "pre_orders",
        "user_tenure_days",
        "is_ios",
        "tier_1",
        "tier_3",
    ]
    return work, feature_cols


def _compute_smd_table(
    df: pd.DataFrame,
    feature_cols: list[str],
    treat_col: str,
    weights: np.ndarray | None = None,
) -> pd.Series:
    t = df[treat_col].to_numpy(dtype=int)
    smds = {}
    for col in feature_cols:
        x = df[col].to_numpy(dtype=float)
        if weights is None:
            m1, m0 = x[t == 1].mean(), x[t == 0].mean()
            v1, v0 = x[t == 1].var(ddof=1), x[t == 0].var(ddof=1)
        else:
            w1, w0 = weights[t == 1], weights[t == 0]
            m1 = np.average(x[t == 1], weights=w1)
            m0 = np.average(x[t == 0], weights=w0)
            v1 = np.average((x[t == 1] - m1) ** 2, weights=w1)
            v0 = np.average((x[t == 0] - m0) ** 2, weights=w0)
        pooled = np.sqrt(0.5 * (v1 + v0))
        smds[col] = (m1 - m0) / pooled if pooled > 0 else 0.0
    return pd.Series(smds)


def run_observational_causal_suite(df: pd.DataFrame, seed: int = 42) -> dict:
    """Run Naive, PSM (ATT), IPW (ATE), and Cross-Fitted AIPW (ATE) on observational dataset."""
    rng = np.random.default_rng(seed)
    work, feature_cols = _build_obs_features(df)
    X = work[feature_cols].to_numpy(dtype=float)
    t = work["opted_in"].to_numpy(dtype=int)
    y = work["post_gmv_30d"].to_numpy(dtype=float)
    true_ate = float(work["true_ite"].mean())

    # 1. Naive Difference-in-Means
    y1, y0 = y[t == 1], y[t == 0]
    naive_est = float(y1.mean() - y0.mean())
    naive_se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))

    # 2. Propensity Score Model (Logistic Regression with standardized covariates)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    ps_model = LogisticRegression(max_iter=500)
    ps_model.fit(X_std, t)
    ps = np.clip(ps_model.predict_proba(X_std)[:, 1], 0.02, 0.98)
    work["propensity_score"] = ps
    logit_ps = np.log(ps / (1.0 - ps))

    # 3. 1:1 Nearest-Neighbor PSM on logit(ps) with caliper = 0.2 * SD(logit_ps)
    caliper = 0.2 * np.std(logit_ps)
    treated_idx = np.where(t == 1)[0]
    control_idx = np.where(t == 0)[0]

    tree = cKDTree(logit_ps[control_idx].reshape(-1, 1))
    dists, nn_pos = tree.query(logit_ps[treated_idx].reshape(-1, 1), k=1)
    within = dists <= caliper
    matched_t = treated_idx[within]
    matched_c = control_idx[nn_pos[within]]

    matched_diffs = y[matched_t] - y[matched_c]
    psm_est = float(np.mean(matched_diffs))
    psm_se = float(np.std(matched_diffs, ddof=1) / np.sqrt(len(matched_diffs)))

    # Covariate balance table (Unmatched vs PSM Matched vs IPW Weighted)
    smd_before = _compute_smd_table(work, feature_cols, "opted_in")
    matched_df = pd.concat([work.iloc[matched_t], work.iloc[matched_c]], ignore_index=True)
    smd_psm = _compute_smd_table(matched_df, feature_cols, "opted_in")

    ipw_weights = np.where(t == 1, 1.0 / ps, 1.0 / (1.0 - ps))
    smd_ipw = _compute_smd_table(work, feature_cols, "opted_in", weights=ipw_weights)

    balance_df = pd.DataFrame(
        {
            "covariate": feature_cols,
            "smd_before": np.round(smd_before.values, 4),
            "smd_psm": np.round(smd_psm.values, 4),
            "smd_ipw": np.round(smd_ipw.values, 4),
            "abs_smd_before": np.round(np.abs(smd_before.values), 4),
            "abs_smd_psm": np.round(np.abs(smd_psm.values), 4),
            "abs_smd_ipw": np.round(np.abs(smd_ipw.values), 4),
        }
    )

    # 4. Hajek (Normalized) IPW Estimator + Bootstrap SE (200 resamples)
    def _hajek_ipw(y_arr: np.ndarray, t_arr: np.ndarray, ps_arr: np.ndarray) -> float:
        w1 = t_arr / ps_arr
        w0 = (1.0 - t_arr) / (1.0 - ps_arr)
        return float(np.sum(w1 * y_arr) / np.sum(w1) - np.sum(w0 * y_arr) / np.sum(w0))

    ipw_est = _hajek_ipw(y, t, ps)
    n = len(y)
    boot_ipw = np.empty(200)
    for b in range(200):
        idx = rng.integers(0, n, size=n)
        boot_ipw[b] = _hajek_ipw(y[idx], t[idx], ps[idx])
    ipw_se = float(np.std(boot_ipw, ddof=1))

    # 5. Cross-Fitted AIPW (Doubly Robust Estimator) with Influence-Function SE
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    mu1_hat = np.zeros(n)
    mu0_hat = np.zeros(n)
    ps_cf = np.zeros(n)

    for train_idx, val_idx in kf.split(X):
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X[train_idx])
        X_va_s = sc.transform(X[val_idx])

        e_mod = LogisticRegression(max_iter=500)
        e_mod.fit(X_tr_s, t[train_idx])
        ps_cf[val_idx] = np.clip(e_mod.predict_proba(X_va_s)[:, 1], 0.02, 0.98)

        m1 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=150, random_state=seed)
        m0 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=150, random_state=seed)
        m1.fit(X[train_idx][t[train_idx] == 1], y[train_idx][t[train_idx] == 1])
        m0.fit(X[train_idx][t[train_idx] == 0], y[train_idx][t[train_idx] == 0])
        mu1_hat[val_idx] = m1.predict(X[val_idx])
        mu0_hat[val_idx] = m0.predict(X[val_idx])

    # Efficient Influence Function (EIF) score for ATE
    psi = (
        (mu1_hat - mu0_hat)
        + (t / ps_cf) * (y - mu1_hat)
        - ((1.0 - t) / (1.0 - ps_cf)) * (y - mu0_hat)
    )
    aipw_est = float(np.mean(psi))
    aipw_se = float(np.std(psi, ddof=1) / np.sqrt(n))

    summary_rows = []
    for name, est, se in [
        ("Naive Diff-in-Means", naive_est, naive_se),
        ("PSM (1:1 Caliper, ATT)", psm_est, psm_se),
        ("IPW (Hajek, ATE)", ipw_est, ipw_se),
        ("AIPW (Doubly Robust, ATE)", aipw_est, aipw_se),
    ]:
        ci_low = est - 1.96 * se
        ci_high = est + 1.96 * se
        bias = est - true_ate
        summary_rows.append(
            {
                "estimator": name,
                "estimate_rmb": round(est, 3),
                "se": round(se, 3),
                "ci_low": round(ci_low, 3),
                "ci_high": round(ci_high, 3),
                "true_ate": round(true_ate, 3),
                "bias_rmb": round(bias, 3),
                "covers_truth": bool(ci_low <= true_ate <= ci_high),
            }
        )

    return {
        "true_ate": round(true_ate, 3),
        "match_rate_pct": round(100.0 * len(matched_t) / len(treated_idx), 2),
        "summary": pd.DataFrame(summary_rows),
        "balance": balance_df,
        "propensity_df": work[["opted_in", "propensity_score"]],
    }


def run_did_analysis(did_df: pd.DataFrame, n_placebo: int = 200, seed: int = 42) -> dict:
    """
    Run Two-Way Fixed Effects DID with city-clustered SEs, Event Study (parallel trends),
    in-time placebo test, and randomized city-assignment permutation placebo test.
    """
    df = did_df.copy()
    true_post_att = float(df.loc[(df["treat_group"] == 1) & (df["post"] == 1), "true_att"].mean())

    # 1. TWFE DID: arpu ~ did_treat + C(city_id) + C(day), clustered by city_id
    twfe_mod = smf.ols("arpu ~ did_treat + C(city_id) + C(day)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["city_id"]}
    )
    att = float(twfe_mod.params["did_treat"])
    se = float(twfe_mod.bse["did_treat"])
    pval = float(twfe_mod.pvalues["did_treat"])
    ci_low, ci_high = twfe_mod.conf_int().loc["did_treat"].tolist()

    # 2. Event Study (reference period: event_time = -1)
    event_times = sorted(df["event_time"].unique())
    ref_t = -1
    es_terms = []
    for k in event_times:
        if k == ref_t:
            continue
        col = f"et_m{abs(k)}" if k < 0 else f"et_p{k}"
        df[col] = ((df["treat_group"] == 1) & (df["event_time"] == k)).astype(int)
        es_terms.append((k, col))

    formula_es = "arpu ~ " + " + ".join([c for _, c in es_terms]) + " + C(city_id) + C(day)"
    es_mod = smf.ols(formula_es, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["city_id"]})

    es_rows = [{"event_time": ref_t, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}]
    pre_pvals = []
    for k, col in es_terms:
        c = float(es_mod.params[col])
        s = float(es_mod.bse[col])
        p = float(es_mod.pvalues[col])
        lo, hi = es_mod.conf_int().loc[col].tolist()
        es_rows.append(
            {
                "event_time": int(k),
                "coef": round(c, 3),
                "se": round(s, 3),
                "ci_low": round(float(lo), 3),
                "ci_high": round(float(hi), 3),
                "p_value": round(p, 4),
            }
        )
        if k < 0:
            pre_pvals.append(p)
    event_study_df = pd.DataFrame(es_rows).sort_values("event_time").reset_index(drop=True)

    # Joint F-test on all pre-treatment leads (parallel trends formal test)
    pre_cols = [col for k, col in es_terms if k < 0]
    r_matrix = np.zeros((len(pre_cols), len(es_mod.params)))
    param_names = list(es_mod.params.index)
    for i, col in enumerate(pre_cols):
        r_matrix[i, param_names.index(col)] = 1.0
    pre_f_test = es_mod.f_test(r_matrix)
    parallel_trends_pval = float(pre_f_test.pvalue)

    # 3. In-Time Placebo Test (pretend treatment started at day 8 using only pre-period days 1..14)
    pre_only = df[df["post"] == 0].copy()
    pre_only["fake_post"] = (pre_only["day"] >= 8).astype(int)
    pre_only["fake_did"] = pre_only["treat_group"] * pre_only["fake_post"]
    placebo_time_mod = smf.ols("arpu ~ fake_did + C(city_id) + C(day)", data=pre_only).fit(
        cov_type="cluster", cov_kwds={"groups": pre_only["city_id"]}
    )
    in_time_placebo = {
        "coef": round(float(placebo_time_mod.params["fake_did"]), 3),
        "se": round(float(placebo_time_mod.bse["fake_did"]), 3),
        "p_value": round(float(placebo_time_mod.pvalues["fake_did"]), 4),
    }

    # 4. Permutation Placebo Test (randomly assign 16 treated cities 200 times)
    rng = np.random.default_rng(seed)
    cities = df["city_id"].unique()
    n_treat_cities = int(df.groupby("city_id")["treat_group"].first().sum())
    # Pre-demean Y by city and day (within-transformation) for fast exact TWFE permutation
    city_means = df.groupby("city_id")["arpu"].transform("mean")
    day_means = df.groupby("day")["arpu"].transform("mean")
    grand_mean = df["arpu"].mean()
    y_tilde = (df["arpu"] - city_means - day_means + grand_mean).to_numpy()
    post_arr = df["post"].to_numpy()
    city_arr = df["city_id"].to_numpy()

    placebo_coefs = np.empty(n_placebo)
    for i in range(n_placebo):
        fake_cities = set(rng.choice(cities, size=n_treat_cities, replace=False))
        d_fake = np.isin(city_arr, list(fake_cities)).astype(float) * post_arr
        # Demean d_fake by city and day
        tmp = pd.DataFrame({"d": d_fake, "city_id": city_arr, "day": df["day"].to_numpy()})
        d_tilde = (
            tmp["d"]
            - tmp.groupby("city_id")["d"].transform("mean")
            - tmp.groupby("day")["d"].transform("mean")
            + tmp["d"].mean()
        ).to_numpy()
        placebo_coefs[i] = float(np.dot(d_tilde, y_tilde) / np.dot(d_tilde, d_tilde))

    perm_pvalue = float(np.mean(np.abs(placebo_coefs) >= abs(att)))

    return {
        "true_post_att": round(true_post_att, 3),
        "twfe_att": round(att, 3),
        "twfe_se_clustered": round(se, 3),
        "twfe_ci": (round(float(ci_low), 3), round(float(ci_high), 3)),
        "twfe_p_value": pval,
        "parallel_trends_f_pval": round(parallel_trends_pval, 4),
        "in_time_placebo": in_time_placebo,
        "permutation_p_value": round(perm_pvalue, 4),
        "placebo_distribution": placebo_coefs,
        "event_study": event_study_df,
    }
