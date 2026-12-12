"""
Module 3: Double Machine Learning (DML), Uplift Modeling (CATE), & ROI Policy Optimizer.

Implements:
1. Cross-Fitted Double Machine Learning (DML / Robinson Partialing-Out) for ATE with orthogonal SE
2. Out-of-sample CATE / Uplift Estimation:
   - DR-Learner (Doubly Robust Pseudo-Outcome Learner)
   - T-Learner (Two-Model Baseline)
   - Naive High-Value Targeting Baseline (predicted organic GMV — demonstrates Sure-Thing trap!)
3. Uplift Evaluation:
   - Out-of-sample Decile Uplift Table
   - Qini Curve & AUUC (Area Under Uplift Curve)
4. ROI & Budget-Constrained Policy Simulator (Top-K% targeting vs Blanket 100% vs Naive)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split


FEATURE_COLS = [
    "city_tier",
    "is_ios",
    "user_tenure_days",
    "is_vip",
    "pre_coupon_usage_rate",
    "pre_active_days",
    "pre_impressions",
    "pre_clicks",
    "pre_orders",
    "pre_gmv",
    "log_pre_gmv",
    "pre_ctr",
]


def prepare_uplift_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["is_ios"] = (work["device_os"] == "iOS").astype(float)
    work["log_pre_gmv"] = np.log1p(work["pre_gmv"])
    work["pre_ctr"] = work["pre_clicks"] / np.maximum(work["pre_impressions"], 1)
    return work


def run_dml_ate(
    df: pd.DataFrame,
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """
    Robinson's Partialing-Out Double Machine Learning (DML) with K-Fold Cross-Fitting.
    Y - m(X) = theta * (T - e(X)) + eps
    """
    work = prepare_uplift_features(df)
    X = work[FEATURE_COLS].to_numpy(dtype=float)
    y = work[outcome_col].to_numpy(dtype=float)
    t = work[treatment_col].to_numpy(dtype=float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    m_hat = np.zeros(len(y))
    e_hat = np.zeros(len(y))

    for tr, va in kf.split(X):
        mod_y = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=120, random_state=seed)
        mod_t = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=80, random_state=seed)
        mod_y.fit(X[tr], y[tr])
        mod_t.fit(X[tr], t[tr])
        m_hat[va] = mod_y.predict(X[va])
        e_hat[va] = np.clip(mod_t.predict(X[va]), 0.05, 0.95)

    y_res = y - m_hat
    t_res = t - e_hat

    theta = float(np.dot(t_res, y_res) / np.dot(t_res, t_res))
    # Neyman-orthogonal influence function SE
    psi_num = t_res * (y_res - theta * t_res)
    j_denom = float(np.mean(t_res ** 2))
    se = float(np.sqrt(np.mean(psi_num ** 2) / (len(y) * (j_denom ** 2))))
    z_stat = theta / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    # Variance reduction vs raw Welch SE
    y1, y0 = y[t == 1], y[t == 0]
    raw_se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
    vr_pct = 100.0 * (1.0 - (se ** 2) / (raw_se ** 2))

    return {
        "outcome": outcome_col,
        "dml_ate": round(theta, 4),
        "dml_se": round(se, 4),
        "ci_low": round(theta - 1.96 * se, 4),
        "ci_high": round(theta + 1.96 * se, 4),
        "p_value": p_val,
        "raw_se": round(raw_se, 4),
        "variance_reduction_pct": round(vr_pct, 2),
    }


def compute_qini_curve(
    y: np.ndarray,
    t: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 20,
) -> tuple[pd.DataFrame, float]:
    """
    Compute cumulative Qini / incremental gain curve and AUUC on out-of-sample test data.
    Incremental gain at top k fraction:
        Gain(k) = (Y_T(k) - Y_C(k) * (N_T(k) / N_C(k))) * (N / N_T_total)
    Normalized per 100,000 targeted population for intuitive business interpretation.
    """
    order = np.argsort(-scores)
    y_ord = y[order]
    t_ord = t[order]
    n = len(y)
    total_scale = 100_000.0 / n  # scale to 100k user campaign

    # Random baseline total incremental gain
    ate_all = y[t == 1].mean() - y[t == 0].mean()

    rows = [{"fraction": 0.0, "incremental_gain": 0.0, "random_gain": 0.0}]
    for b in range(1, n_bins + 1):
        frac = b / n_bins
        k = int(round(frac * n))
        yk = y_ord[:k]
        tk = t_ord[:k]
        nt = np.sum(tk == 1)
        nc = np.sum(tk == 0)
        if nt > 0 and nc > 0:
            uplift_k = yk[tk == 1].mean() - yk[tk == 0].mean()
            inc_gain = uplift_k * k * total_scale
        else:
            inc_gain = 0.0
        rows.append(
            {
                "fraction": round(frac, 3),
                "incremental_gain": round(float(inc_gain), 2),
                "random_gain": round(float(ate_all * k * total_scale), 2),
            }
        )

    curve_df = pd.DataFrame(rows)
    # AUUC (area between model curve and random baseline, normalized by 100k)
    auc_model = float(np.trapezoid(curve_df["incremental_gain"], curve_df["fraction"]))
    auc_random = float(np.trapezoid(curve_df["random_gain"], curve_df["fraction"]))
    qini_coeff = round((auc_model - auc_random) / 100_000.0, 4)
    return curve_df, qini_coeff


def run_uplift_and_policy_suite(df: pd.DataFrame, seed: int = 42) -> dict:
    """
    Train DR-Learner, T-Learner, and Naive Baseline on 60% train split,
    evaluate out-of-sample on 40% test split, and simulate ROI-optimal targeting policies.
    """
    work = prepare_uplift_features(df)
    train_df, test_df = train_test_split(
        work, test_size=0.40, random_state=seed, stratify=work["treatment"]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_tr = train_df[FEATURE_COLS].to_numpy(dtype=float)
    t_tr = train_df["treatment"].to_numpy(dtype=int)
    y_profit_tr = train_df["net_profit"].to_numpy(dtype=float)
    y_gmv_tr = train_df["post_gmv"].to_numpy(dtype=float)

    X_te = test_df[FEATURE_COLS].to_numpy(dtype=float)
    t_te = test_df["treatment"].to_numpy(dtype=int)
    y_profit_te = test_df["net_profit"].to_numpy(dtype=float)
    y_gmv_te = test_df["post_gmv"].to_numpy(dtype=float)
    cost_te = test_df["coupon_cost"].to_numpy(dtype=float)
    unsub_te = test_df["unsubscribed"].to_numpy(dtype=float)

    # 1. T-Learner on net_profit
    m1_t = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150, random_state=seed)
    m0_t = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150, random_state=seed)
    m1_t.fit(X_tr[t_tr == 1], y_profit_tr[t_tr == 1])
    m0_t.fit(X_tr[t_tr == 0], y_profit_tr[t_tr == 0])
    tau_t_learner = m1_t.predict(X_te) - m0_t.predict(X_te)

    # 2. DR-Learner (Doubly Robust CATE Learner with 5-fold cross-fitting on train set)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    mu1_oof = np.zeros(len(train_df))
    mu0_oof = np.zeros(len(train_df))
    p_treat = float(t_tr.mean())  # RCT known propensity = 0.50

    for tr_i, va_i in kf.split(X_tr):
        f1 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=130, random_state=seed)
        f0 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=130, random_state=seed)
        f1.fit(X_tr[tr_i][t_tr[tr_i] == 1], y_profit_tr[tr_i][t_tr[tr_i] == 1])
        f0.fit(X_tr[tr_i][t_tr[tr_i] == 0], y_profit_tr[tr_i][t_tr[tr_i] == 0])
        mu1_oof[va_i] = f1.predict(X_tr[va_i])
        mu0_oof[va_i] = f0.predict(X_tr[va_i])

    # Doubly robust pseudo-outcome for individual net-profit CATE
    dr_pseudo = (
        (mu1_oof - mu0_oof)
        + (t_tr / p_treat) * (y_profit_tr - mu1_oof)
        - ((1.0 - t_tr) / (1.0 - p_treat)) * (y_profit_tr - mu0_oof)
    )
    dr_final = HistGradientBoostingRegressor(
        max_depth=4, learning_rate=0.04, max_iter=140, min_samples_leaf=80, random_state=seed
    )
    dr_final.fit(X_tr, dr_pseudo)
    tau_dr_learner = dr_final.predict(X_te)

    # 3. Naive Baseline: target users with highest predicted organic baseline GMV (Sure-Thing trap!)
    m0_gmv = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=120, random_state=seed)
    m0_gmv.fit(X_tr[t_tr == 0], y_gmv_tr[t_tr == 0])
    naive_score = m0_gmv.predict(X_te)

    # Qini Curves on out-of-sample Net Profit
    qini_dr, qini_coeff_dr = compute_qini_curve(y_profit_te, t_te, tau_dr_learner)
    qini_t, qini_coeff_t = compute_qini_curve(y_profit_te, t_te, tau_t_learner)
    qini_naive, qini_coeff_naive = compute_qini_curve(y_profit_te, t_te, naive_score)

    # Out-of-sample Decile Analysis for DR-Learner
    test_eval = test_df[
        ["user_id", "city_tier", "device_os", "is_vip", "pre_coupon_usage_rate", "pre_gmv", "treatment", "post_gmv", "coupon_cost", "net_profit", "unsubscribed", "true_cate_profit"]
    ].copy()
    test_eval["pred_cate_dr"] = np.round(tau_dr_learner, 3)
    test_eval["pred_cate_t"] = np.round(tau_t_learner, 3)
    test_eval["naive_score"] = np.round(naive_score, 3)
    test_eval["decile"] = pd.qcut(test_eval["pred_cate_dr"].rank(method="first"), 10, labels=list(range(10, 0, -1))).astype(int)

    decile_rows = []
    for dec in range(1, 11):
        sub = test_eval[test_eval["decile"] == dec]
        sub_t = sub[sub["treatment"] == 1]
        sub_c = sub[sub["treatment"] == 0]
        gmv_lift = float(sub_t["post_gmv"].mean() - sub_c["post_gmv"].mean())
        profit_lift = float(sub_t["net_profit"].mean() - sub_c["net_profit"].mean())
        cost_t = float(sub_t["coupon_cost"].mean())
        unsub_lift = float(sub_t["unsubscribed"].mean() - sub_c["unsubscribed"].mean())
        decile_rows.append(
            {
                "decile": dec,
                "n_users": len(sub),
                "vip_share_pct": round(100.0 * float(sub["is_vip"].mean()), 1),
                "avg_price_sens": round(float(sub["pre_coupon_usage_rate"].mean()), 3),
                "pred_profit_uplift": round(float(sub["pred_cate_dr"].mean()), 2),
                "actual_profit_uplift": round(profit_lift, 2),
                "actual_gmv_uplift": round(gmv_lift, 2),
                "subsidy_cost_per_user": round(cost_t, 2),
                "gmv_roi": round(gmv_lift / cost_t, 2) if cost_t > 0 else 0.0,
                "unsub_lift_pp": round(100.0 * unsub_lift, 3),
            }
        )
    decile_df = pd.DataFrame(decile_rows)

    # Policy Simulation Curve: Target Top K% ranked by DR-Learner (scaled to 100,000 users)
    order = np.argsort(-tau_dr_learner)
    n_test = len(test_df)
    scale = 100_000.0 / n_test

    policy_rows = []
    for pct in range(5, 105, 5):
        k = int(round((pct / 100.0) * n_test))
        idx = order[:k]
        tk = t_te[idx]
        gmv_lift_u = float(y_gmv_te[idx][tk == 1].mean() - y_gmv_te[idx][tk == 0].mean())
        profit_lift_u = float(y_profit_te[idx][tk == 1].mean() - y_profit_te[idx][tk == 0].mean())
        cost_u = float(cost_te[idx][tk == 1].mean())
        unsub_lift_u = float(unsub_te[idx][tk == 1].mean() - unsub_te[idx][tk == 0].mean())

        targeted_users_100k = int(round(k * scale))
        total_inc_gmv = gmv_lift_u * targeted_users_100k
        total_inc_profit = profit_lift_u * targeted_users_100k
        total_cost = cost_u * targeted_users_100k
        total_extra_unsubs = unsub_lift_u * targeted_users_100k

        policy_rows.append(
            {
                "target_pct": pct,
                "targeted_users": targeted_users_100k,
                "inc_gmv_rmb": round(total_inc_gmv, 0),
                "inc_net_profit_rmb": round(total_inc_profit, 0),
                "subsidy_cost_rmb": round(total_cost, 0),
                "gmv_roi": round(total_inc_gmv / total_cost, 2) if total_cost > 0 else 0.0,
                "net_profit_roi": round(total_inc_profit / total_cost, 3) if total_cost > 0 else 0.0,
                "extra_unsubscribes": round(total_extra_unsubs, 0),
            }
        )
    policy_df = pd.DataFrame(policy_rows)

    best_idx = int(policy_df["inc_net_profit_rmb"].idxmax())
    best_policy = policy_df.loc[best_idx].to_dict()
    blanket_policy = policy_df[policy_df["target_pct"] == 100].iloc[0].to_dict()

    return {
        "qini_dr": qini_dr,
        "qini_t": qini_t,
        "qini_naive": qini_naive,
        "qini_coeffs": {
            "DR-Learner": qini_coeff_dr,
            "T-Learner": qini_coeff_t,
            "Naive High-Value": qini_coeff_naive,
        },
        "decile_table": decile_df,
        "policy_curve": policy_df,
        "best_policy": best_policy,
        "blanket_policy": blanket_policy,
        "test_scored": test_eval,
    }
