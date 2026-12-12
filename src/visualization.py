"""Publication-quality static figures for the Executive Report and GitHub README."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "axes.edgecolor": "#D5DCE6",
        "axes.grid": True,
        "grid.color": "#E6ECF2",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D5DCE6",
    }
)


def plot_cuped_and_peeking(
    cuped_res: dict,
    lin_res: dict,
    dml_res: dict,
    peeking_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Variance Reduction Forest Plot
    ax = axes[0]
    methods = [
        "Raw Welch\n(Baseline)",
        f"CUPED\n(VR={cuped_res['variance_reduction_pct']}%)",
        f"Lin's Reg Adj\n(VR={lin_res['variance_reduction_pct']}%)",
        f"DML Partial-Out\n(VR={dml_res['variance_reduction_pct']}%)",
    ]
    ests = [cuped_res["raw_lift"], cuped_res["cuped_lift"], lin_res["ate"], dml_res["dml_ate"]]
    ses = [cuped_res["raw_se"], cuped_res["cuped_se"], lin_res["se"], dml_res["dml_se"]]
    colors = ["#64748B", "#2563EB", "#0D9488", "#7C3AED"]
    y_pos = np.arange(len(methods))[::-1]

    for y_i, est, se, col in zip(y_pos, ests, ses, colors):
        ax.errorbar(
            est, y_i, xerr=1.96 * se, fmt="o", color=col, ecolor=col,
            elinewidth=2.5, capsize=5, markersize=8
        )
        ax.text(est, y_i + 0.16, f"+{est:.2f} ± {1.96*se:.2f} (SE={se:.3f})", ha="center", fontsize=9, color="#1E293B")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Estimated GMV Lift per User (RMB) with 95% CI")
    ax.set_title("A. Variance Reduction Comparison (N=100,000 RCT)")
    ax.set_ylim(-0.5, len(methods) - 0.3)

    # Panel B: Peeking vs O'Brien-Fleming Sequential Boundary
    ax = axes[1]
    ax.plot(peeking_df["day"], 100 * peeking_df["naive_cumulative_fpr"], "o-", color="#DC2626", lw=2.3, label="Naive Daily Peeking (z > 1.96)")
    ax.plot(peeking_df["day"], 100 * peeking_df["obf_cumulative_fpr"], "s-", color="#059669", lw=2.3, label="O'Brien-Fleming Sequential Boundary")
    ax.axhline(5.0, color="#334155", linestyle=":", lw=1.6, label="Nominal α = 5%")
    ax.set_xlabel("Experiment Day (Cumulative Peeks)")
    ax.set_ylabel("Cumulative False Positive Rate (%)")
    ax.set_title("B. Peeking Problem vs Group Sequential Control (2,000 A/A Sims)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, max(28, 100 * peeking_df["naive_cumulative_fpr"].max() + 3))

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_observational_causal(obs_res: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Estimator Comparison vs Ground Truth
    ax = axes[0]
    summ = obs_res["summary"]
    true_ate = obs_res["true_ate"]
    y_pos = np.arange(len(summ))[::-1]
    colors = ["#DC2626", "#F59E0B", "#2563EB", "#059669"]

    ax.axvline(true_ate, color="#0F172A", linestyle="--", lw=1.8, label=f"True ATE = +{true_ate:.1f} RMB")
    for y_i, (_, row), col in zip(y_pos, summ.iterrows(), colors):
        ax.errorbar(
            row["estimate_rmb"], y_i, xerr=1.96 * row["se"], fmt="o",
            color=col, ecolor=col, elinewidth=2.5, capsize=5, markersize=8
        )
        ax.text(
            row["estimate_rmb"], y_i + 0.17,
            f"{row['estimate_rmb']:.2f} (SE={row['se']:.2f})",
            ha="center", fontsize=9, color="#1E293B"
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(summ["estimator"])
    ax.set_xlabel("Estimated 30-Day GMV Effect (RMB) with 95% CI")
    ax.set_title("A. Selection Bias Removal: Naive vs PSM / IPW / AIPW")
    ax.legend(loc="lower right")
    ax.set_ylim(-0.5, len(summ) - 0.25)

    # Panel B: Covariate Balance Love Plot
    ax = axes[1]
    bal = obs_res["balance"].sort_values("abs_smd_before", ascending=True)
    y_b = np.arange(len(bal))
    ax.scatter(bal["abs_smd_before"], y_b, color="#DC2626", s=65, marker="x", lw=2.2, label="Unmatched (Raw)")
    ax.scatter(bal["abs_smd_psm"], y_b, color="#F59E0B", s=55, marker="s", label="PSM (1:1 Caliper)")
    ax.scatter(bal["abs_smd_ipw"], y_b, color="#059669", s=55, marker="o", label="IPW Weighted")
    ax.axvline(0.10, color="#64748B", linestyle="--", lw=1.4, label="Balance Threshold (|SMD| < 0.10)")
    ax.set_yticks(y_b)
    ax.set_yticklabels(bal["covariate"])
    ax.set_xlabel("Absolute Standardized Mean Difference (|SMD|)")
    ax.set_title("B. Love Plot: Pre-Treatment Covariate Balance")
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_did_event_study_and_placebo(did_res: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: Event Study
    ax = axes[0]
    es = did_res["event_study"]
    ax.axhline(0.0, color="#475569", linestyle="-", lw=1.2)
    ax.axvline(-0.5, color="#DC2626", linestyle="--", lw=1.6, label="Rollout Launch (Event Time = 0)")
    ax.fill_between(es["event_time"], es["ci_low"], es["ci_high"], color="#3B82F6", alpha=0.18, label="95% Clustered CI")
    ax.plot(es["event_time"], es["coef"], "o-", color="#1D4ED8", lw=2.0, markersize=4.5, label="Event-Study Coef")
    ax.set_xlabel("Days Relative to Regional Rollout (Ref = Day -1)")
    ax.set_ylabel("Daily ARPU Effect (RMB)")
    ax.set_title(
        f"A. DID Event Study (TWFE ATT=+{did_res['twfe_att']:.2f}, Pre-Trend F p={did_res['parallel_trends_f_pval']:.2f})"
    )
    ax.legend(loc="upper left")

    # Panel B: Permutation Placebo Test
    ax = axes[1]
    placebo = did_res["placebo_distribution"]
    ax.hist(placebo, bins=24, color="#94A3B8", edgecolor="white", alpha=0.85, label="200 Random City Permutations")
    ax.axvline(did_res["twfe_att"], color="#DC2626", linestyle="--", lw=2.4, label=f"Observed ATT = +{did_res['twfe_att']:.2f} (p={did_res['permutation_p_value']:.3f})")
    ax.set_xlabel("Placebo TWFE Estimate (RMB)")
    ax.set_ylabel("Frequency")
    ax.set_title("B. Permutation Placebo Test (Randomly Assigned Treated Cities)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_uplift_qini_and_deciles(uplift_res: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: Qini Curve
    ax = axes[0]
    q_dr = uplift_res["qini_dr"]
    q_t = uplift_res["qini_t"]
    q_nv = uplift_res["qini_naive"]
    qc = uplift_res["qini_coeffs"]

    ax.plot(100 * q_dr["fraction"], q_dr["incremental_gain"] / 1e4, "o-", color="#059669", lw=2.4, markersize=4, label=f"DR-Learner (Qini={qc['DR-Learner']:.2f})")
    ax.plot(100 * q_t["fraction"], q_t["incremental_gain"] / 1e4, "s--", color="#2563EB", lw=2.0, markersize=3.5, label=f"T-Learner (Qini={qc['T-Learner']:.2f})")
    ax.plot(100 * q_nv["fraction"], q_nv["incremental_gain"] / 1e4, "^:", color="#DC2626", lw=2.0, markersize=4, label=f"Naive High-Value (Qini={qc['Naive High-Value']:.2f})")
    ax.plot(100 * q_dr["fraction"], q_dr["random_gain"] / 1e4, "--", color="#64748B", lw=1.5, label="Random Targeting")
    ax.axhline(0.0, color="#334155", lw=1.0, alpha=0.6)
    ax.set_xlabel("Targeted Population (%) Ranked by Model Score")
    ax.set_ylabel("Cumulative Incremental Net Profit (10k RMB / 100k Users)")
    ax.set_title("A. Out-of-Sample Qini Curve (Net Profit Uplift)")
    ax.legend(loc="lower left")

    # Panel B: Decile Actual Net Profit Uplift
    ax = axes[1]
    dec = uplift_res["decile_table"]
    bar_colors = ["#059669" if v > 0 else "#DC2626" for v in dec["actual_profit_uplift"]]
    ax.bar(dec["decile"], dec["actual_profit_uplift"], color=bar_colors, edgecolor="white", width=0.72)
    ax.axhline(0.0, color="#1E293B", lw=1.2)
    for _, r in dec.iterrows():
        offset = 0.25 if r["actual_profit_uplift"] >= 0 else -0.55
        ax.text(r["decile"], r["actual_profit_uplift"] + offset, f"{r['actual_profit_uplift']:+.1f}", ha="center", fontsize=8.8)
    ax.set_xticks(dec["decile"])
    ax.set_xlabel("Predicted Uplift Decile (1 = Top Persuadables, 10 = Sure-Things / VIPs)")
    ax.set_ylabel("Actual Out-of-Sample Net Profit Lift (RMB / User)")
    ax.set_title("B. Out-of-Sample Decile Calibration (DR-Learner)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roi_policy_frontier(uplift_res: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    pol = uplift_res["policy_curve"]
    best = uplift_res["best_policy"]
    blanket = uplift_res["blanket_policy"]

    # Panel A: Profit vs Cost Frontier
    ax = axes[0]
    ax.plot(pol["target_pct"], pol["inc_net_profit_rmb"] / 1e4, "o-", color="#059669", lw=2.5, label="Incremental Net Profit (10k RMB)")
    ax.plot(pol["target_pct"], pol["subsidy_cost_rmb"] / 1e4, "s--", color="#F59E0B", lw=2.0, label="Subsidy Budget Spent (10k RMB)")
    ax.axvline(best["target_pct"], color="#0D9488", linestyle=":", lw=2.0, label=f"Optimal Cutoff = Top {int(best['target_pct'])}%")
    ax.axhline(0.0, color="#334155", lw=1.0)
    ax.set_xlabel("Targeted Population Share (%)")
    ax.set_ylabel("10,000 RMB (per 100k Users)")
    ax.set_title("A. Profit & Subsidy Frontier by Targeting Threshold")
    ax.legend(loc="upper left")

    # Panel B: Blanket vs Optimal Uplift Comparison
    ax = axes[1]
    labels = ["Incremental\nNet Profit\n(10k RMB)", "Subsidy Cost\n(10k RMB)", "GMV ROI\n(x)", "Extra\nUnsubscribes\n(per 100)"]
    blanket_vals = [
        blanket["inc_net_profit_rmb"] / 1e4,
        blanket["subsidy_cost_rmb"] / 1e4,
        blanket["gmv_roi"],
        blanket["extra_unsubscribes"] / 100.0,
    ]
    best_vals = [
        best["inc_net_profit_rmb"] / 1e4,
        best["subsidy_cost_rmb"] / 1e4,
        best["gmv_roi"],
        best["extra_unsubscribes"] / 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, blanket_vals, width=w, color="#94A3B8", label="Blanket 100% Subsidy")
    b2 = ax.bar(x + w / 2, best_vals, width=w, color="#059669", label=f"DR-Learner Top {int(best['target_pct'])}%")
    ax.axhline(0.0, color="#1E293B", lw=1.0)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + (0.6 if h >= 0 else -1.5), f"{h:.1f}", ha="center", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("B. Business Impact: Blanket vs Optimal Uplift Targeting")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
