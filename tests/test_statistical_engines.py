"""Unit tests verifying core statistical properties of the growth analytics engines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_ab_experiment, generate_observational_vip_perk, generate_did_city_panel
from src.ab_testing import check_srm, cuped_analysis, delta_method_ratio_test, lins_regression_adjustment
from src.causal_inference import run_observational_causal_suite, run_did_analysis
from src.uplift_dml import run_dml_ate


def test_srm_detects_bug_and_passes_clean() -> None:
    ab_clean, ab_bug = generate_ab_experiment(n=100_000, seed=42)
    res_clean = check_srm(ab_clean)
    res_bug = check_srm(ab_bug, slice_cols=["device_os"])
    assert not res_clean["srm_alert"]
    assert res_bug["p_value"] < 0.05
    android_row = res_bug["slices"][res_bug["slices"]["segment"] == "Android"].iloc[0]
    assert bool(android_row["srm_alert"])


def test_cuped_and_lin_reduce_variance_substantially() -> None:
    ab_df, _ = generate_ab_experiment(n=20_000, seed=2)
    cuped = cuped_analysis(ab_df, "post_gmv", "pre_gmv")
    lin = lins_regression_adjustment(ab_df, "post_gmv", ["pre_gmv", "pre_active_days", "is_vip"])
    assert cuped["variance_reduction_pct"] > 40.0
    assert cuped["cuped_se"] < cuped["raw_se"]
    assert lin["variance_reduction_pct"] >= cuped["variance_reduction_pct"] - 1.0


def test_delta_method_ratio_metric() -> None:
    ab_df, _ = generate_ab_experiment(n=15_000, seed=3)
    res = delta_method_ratio_test(ab_df, "post_clicks", "post_impressions", metric_name="CTR")
    assert res["se"] > 0
    assert res["abs_lift"] > 0
    assert res["p_value"] < 0.01


def test_aipw_removes_selection_bias() -> None:
    obs_df = generate_observational_vip_perk(n=15_000, seed=4)
    res = run_observational_causal_suite(obs_df, seed=4)
    summ = res["summary"].set_index("estimator")
    naive_bias = abs(summ.loc["Naive Diff-in-Means", "bias_rmb"])
    aipw_bias = abs(summ.loc["AIPW (Doubly Robust, ATE)", "bias_rmb"])
    assert naive_bias > 50.0
    assert aipw_bias < 3.0


def test_did_recovers_att_and_passes_placebo() -> None:
    did_df = generate_did_city_panel(n_cities=40, n_days=28, seed=77)
    res = run_did_analysis(did_df, n_placebo=60, seed=77)
    assert abs(res["twfe_att"] - res["true_post_att"]) < 1.5
    assert res["in_time_placebo"]["p_value"] > 0.05
    assert res["permutation_p_value"] < 0.05


def test_dml_ate_reduces_variance() -> None:
    ab_df, _ = generate_ab_experiment(n=12_000, seed=5)
    res = run_dml_ate(ab_df, outcome_col="post_gmv", n_splits=3, seed=5)
    assert res["variance_reduction_pct"] > 40.0
    assert res["dml_se"] < res["raw_se"]
