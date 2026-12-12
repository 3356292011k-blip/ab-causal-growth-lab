"""
End-to-End Reproducible Pipeline for the Applied Statistics Growth Analytics Lab.

Runs:
1. Synthetic DGP generation (or loads existing Parquet data)
2. DuckDB SQL analytics layer
3. Module 1: A/B Testing, SRM diagnostics, Balance, Delta Method, CUPED, Lin's Reg Adj, Peeking Simulation
4. Module 2: Observational Causal Inference (Naive vs PSM vs IPW vs AIPW) + Panel DID & Event Study
5. Module 3: Double Machine Learning (DML), DR-Learner & T-Learner Uplift Modeling, & ROI Policy Optimizer
6. Saves all tables, JSON metrics summary, and 5 publication-quality figures into reports/
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from src.data_generator import generate_all_datasets
from src.sql_layer import run_sql_queries
from src.ab_testing import (
    check_srm,
    check_covariate_balance,
    cuped_analysis,
    lins_regression_adjustment,
    evaluate_experiment_scorecard,
    compute_mde_curve,
    simulate_peeking_vs_sequential,
)
from src.causal_inference import run_observational_causal_suite, run_did_analysis
from src.uplift_dml import run_dml_ate, run_uplift_and_policy_suite
from src.visualization import (
    plot_cuped_and_peeking,
    plot_observational_causal,
    plot_did_event_study_and_placebo,
    plot_uplift_qini_and_deciles,
    plot_roi_policy_frontier,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    sql_dir = root / "sql"
    reports_dir = root / "reports"
    fig_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("1/6 Generating realistic datasets...")
    generate_all_datasets(data_dir)

    print("2/6 Running DuckDB SQL analytical layer...")
    sql_results = run_sql_queries(data_dir, sql_dir)
    for name, df_sql in sql_results.items():
        df_sql.to_csv(reports_dir / f"sql_{name}.csv", index=False)

    ab_df = pd.read_parquet(data_dir / "ab_experiment_users.parquet")
    srm_bug_df = pd.read_parquet(data_dir / "ab_srm_bug_sample.parquet")
    obs_df = pd.read_parquet(data_dir / "observational_vip_perk.parquet")
    did_df = pd.read_parquet(data_dir / "did_city_panel.parquet")

    print("3/6 Running Module 1: A/B Testing, CUPED, Delta Method, & Sequential Simulation...")
    srm_clean = check_srm(ab_df, slice_cols=["device_os", "city_tier"])
    srm_bug = check_srm(srm_bug_df, slice_cols=["device_os", "city_tier"])
    balance_ab = check_covariate_balance(
        ab_df,
        ["pre_gmv", "pre_active_days", "pre_orders", "pre_impressions", "user_tenure_days", "is_vip", "pre_coupon_usage_rate"],
    )
    cuped_gmv = cuped_analysis(ab_df, "post_gmv", "pre_gmv")
    lin_gmv = lins_regression_adjustment(ab_df, "post_gmv", ["pre_gmv", "pre_active_days", "pre_orders", "is_vip"])
    scorecard = evaluate_experiment_scorecard(ab_df)
    mde_curve = compute_mde_curve(
        baseline_std=float(ab_df.loc[ab_df["treatment"] == 0, "post_gmv"].std(ddof=1)),
        sample_sizes_per_arm=[5_000, 10_000, 20_000, 35_000, 50_000, 80_000],
        cuped_vr=cuped_gmv["variance_reduction_pct"] / 100.0,
    )
    peeking_df = simulate_peeking_vs_sequential(n_sim=2000, n_looks=14)

    scorecard.to_csv(reports_dir / "ab_scorecard.csv", index=False)
    balance_ab.to_csv(reports_dir / "ab_balance.csv", index=False)
    mde_curve.to_csv(reports_dir / "ab_mde_curve.csv", index=False)
    peeking_df.to_csv(reports_dir / "ab_peeking_sim.csv", index=False)

    print("4/6 Running Module 2: Observational Causal Inference (PSM/IPW/AIPW) & Panel DID...")
    obs_res = run_observational_causal_suite(obs_df)
    did_res = run_did_analysis(did_df, n_placebo=200)

    obs_res["summary"].to_csv(reports_dir / "obs_causal_summary.csv", index=False)
    obs_res["balance"].to_csv(reports_dir / "obs_balance.csv", index=False)
    did_res["event_study"].to_csv(reports_dir / "did_event_study.csv", index=False)

    print("5/6 Running Module 3: Double Machine Learning (DML), Uplift Modeling, & ROI Optimizer...")
    dml_gmv = run_dml_ate(ab_df, outcome_col="post_gmv")
    uplift_res = run_uplift_and_policy_suite(ab_df)

    uplift_res["decile_table"].to_csv(reports_dir / "uplift_deciles.csv", index=False)
    uplift_res["policy_curve"].to_csv(reports_dir / "uplift_policy_curve.csv", index=False)
    uplift_res["qini_dr"].to_csv(reports_dir / "uplift_qini_dr.csv", index=False)
    uplift_res["qini_t"].to_csv(reports_dir / "uplift_qini_t.csv", index=False)
    uplift_res["qini_naive"].to_csv(reports_dir / "uplift_qini_naive.csv", index=False)
    uplift_res["test_scored"].to_parquet(reports_dir / "uplift_test_scored.parquet", index=False)

    print("6/6 Rendering publication-quality figures & exporting JSON summary...")
    plot_cuped_and_peeking(cuped_gmv, lin_gmv, dml_gmv, peeking_df, fig_dir / "01_cuped_and_peeking.png")
    plot_observational_causal(obs_res, fig_dir / "02_observational_causal_comparison.png")
    plot_did_event_study_and_placebo(did_res, fig_dir / "03_did_event_study_and_placebo.png")
    plot_uplift_qini_and_deciles(uplift_res, fig_dir / "04_uplift_qini_and_deciles.png")
    plot_roi_policy_frontier(uplift_res, fig_dir / "05_roi_policy_frontier.png")

    summary_payload = {
        "ab_testing": {
            "srm_clean": {k: v for k, v in srm_clean.items() if k != "slices"},
            "srm_bug": {k: v for k, v in srm_bug.items() if k != "slices"},
            "srm_bug_slices": srm_bug["slices"].to_dict(orient="records"),
            "cuped_gmv": cuped_gmv,
            "lin_gmv": lin_gmv,
            "dml_gmv": dml_gmv,
            "peeking_day14_naive_fpr": float(peeking_df.iloc[-1]["naive_cumulative_fpr"]),
            "peeking_day14_obf_fpr": float(peeking_df.iloc[-1]["obf_cumulative_fpr"]),
        },
        "observational_causal": {
            "true_ate": obs_res["true_ate"],
            "match_rate_pct": obs_res["match_rate_pct"],
            "estimators": obs_res["summary"].to_dict(orient="records"),
        },
        "did_panel": {
            "true_post_att": did_res["true_post_att"],
            "twfe_att": did_res["twfe_att"],
            "twfe_se_clustered": did_res["twfe_se_clustered"],
            "twfe_ci": did_res["twfe_ci"],
            "twfe_p_value": did_res["twfe_p_value"],
            "parallel_trends_f_pval": did_res["parallel_trends_f_pval"],
            "in_time_placebo": did_res["in_time_placebo"],
            "permutation_p_value": did_res["permutation_p_value"],
        },
        "uplift_policy": {
            "qini_coeffs": uplift_res["qini_coeffs"],
            "best_policy": uplift_res["best_policy"],
            "blanket_policy": uplift_res["blanket_policy"],
        },
    }
    (reports_dir / "pipeline_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nPipeline completed successfully! Summary saved to reports/pipeline_summary.json")
    print(json.dumps(summary_payload["uplift_policy"], indent=2, ensure_ascii=False))
    print("\nDID Summary:", json.dumps(summary_payload["did_panel"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
