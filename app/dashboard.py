"""
Interactive Decision Dashboard for the Applied Statistics Growth Analytics Lab.

Launch with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ab_testing import compute_sample_size_continuous


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="AB Testing & Causal Growth Lab",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_artifacts() -> dict:
    summary = json.loads((REPORTS / "pipeline_summary.json").read_text(encoding="utf-8"))
    return {
        "summary": summary,
        "sql_funnel": pd.read_csv(REPORTS / "sql_01_ab_metrics_funnel.csv"),
        "sql_segments": pd.read_csv(REPORTS / "sql_02_segment_diagnostics.csv"),
        "sql_did": pd.read_csv(REPORTS / "sql_03_did_panel_summary.csv"),
        "scorecard": pd.read_csv(REPORTS / "ab_scorecard.csv"),
        "balance_ab": pd.read_csv(REPORTS / "ab_balance.csv"),
        "peeking": pd.read_csv(REPORTS / "ab_peeking_sim.csv"),
        "obs_summary": pd.read_csv(REPORTS / "obs_causal_summary.csv"),
        "obs_balance": pd.read_csv(REPORTS / "obs_balance.csv"),
        "did_es": pd.read_csv(REPORTS / "did_event_study.csv"),
        "deciles": pd.read_csv(REPORTS / "uplift_deciles.csv"),
        "policy": pd.read_csv(REPORTS / "uplift_policy_curve.csv"),
        "qini_dr": pd.read_csv(REPORTS / "uplift_qini_dr.csv"),
        "qini_t": pd.read_csv(REPORTS / "uplift_qini_t.csv"),
        "qini_naive": pd.read_csv(REPORTS / "uplift_qini_naive.csv"),
        "test_scored": pd.read_parquet(REPORTS / "uplift_test_scored.parquet"),
    }


def main() -> None:
    if not (REPORTS / "pipeline_summary.json").exists():
        st.error("Pipeline artifacts not found. Please run `python run_all.py` first.")
        return

    data = load_artifacts()
    summary = data["summary"]

    st.title("📊 电商增长策略：A/B实验平台与因果推断决策系统")
    st.caption(
        "Applied Statistics Portfolio Project · CUPED / Delta Method / PSM / AIPW / TWFE-DID / Double Machine Learning & Uplift Policy Optimization"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. 核心业务结论 (Executive)",
            "2. A/B实验与方差缩减 (CUPED)",
            "3. 观测因果与准实验 (PSM/AIPW/DID)",
            "4. Uplift建模与预算ROI模拟器",
        ]
    )

    # ---------------- TAB 1: EXECUTIVE ----------------
    with tab1:
        ab_cuped = summary["ab_testing"]["cuped_gmv"]
        best_pol = summary["uplift_policy"]["best_policy"]
        blanket_pol = summary["uplift_policy"]["blanket_policy"]
        aipw_row = [r for r in summary["observational_causal"]["estimators"] if "AIPW" in r["estimator"]][0]
        did_p = summary["did_panel"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "CUPED 方差缩减率",
            f"{ab_cuped['variance_reduction_pct']}%",
            f"等效样本量 ×{ab_cuped['effective_sample_multiplier']}",
        )
        c2.metric(
            "AIPW 去偏后真实因果效应",
            f"+¥{aipw_row['estimate_rmb']:.2f}",
            f"消除选择偏差 ¥{131.4 - aipw_row['estimate_rmb']:.0f}+",
        )
        c3.metric(
            "DID 区域补贴日均 ARPU 提升",
            f"+¥{did_p['twfe_att']:.2f}",
            f"平行趋势 F检验 p={did_p['parallel_trends_f_pval']:.2f}",
        )
        budget_save = 100.0 * (1.0 - best_pol["subsidy_cost_rmb"] / max(blanket_pol["subsidy_cost_rmb"], 1))
        c4.metric(
            f"最优定向策略 (Top {int(best_pol['target_pct'])}%)",
            f"净利润 +¥{best_pol['inc_net_profit_rmb']/1e4:.1f}万",
            f"补贴预算节省 {budget_save:.1f}%",
        )

        st.subheader("SQL 漏斗与核心指标汇总 (`sql/01_ab_metrics_funnel.sql`)")
        st.dataframe(data["sql_funnel"], use_container_width=True, hide_index=True)

        st.subheader("分群异质性诊断：为什么全量发券会亏损？(`sql/02_segment_diagnostics.sql`)")
        st.dataframe(data["sql_segments"], use_container_width=True, hide_index=True)

    # ---------------- TAB 2: A/B TESTING & CUPED ----------------
    with tab2:
        st.subheader("实验指标记分卡（含 Delta Method 比率指标 & Benjamini-Hochberg FDR 多重检验校正）")
        st.dataframe(data["scorecard"], use_container_width=True, hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("SRM 分流健康度诊断（正常实验 vs 埋点丢失故障模拟）")
            srm_c = summary["ab_testing"]["srm_clean"]
            srm_b = summary["ab_testing"]["srm_bug"]
            st.success(
                f"正式实验 SRM 检验通过：实验组占比 {srm_c['treat_share_pct']}%，χ²={srm_c['chi2_stat']}，p={srm_c['p_value']}"
            )
            st.warning(
                f"故障日志模拟 SRM 报警：实验组占比 {srm_b['treat_share_pct']}%，χ²={srm_b['chi2_stat']}，p={srm_b['p_value']}（切片定位为 Android 端实验组上报丢失）"
            )
            st.dataframe(pd.DataFrame(summary["ab_testing"]["srm_bug_slices"]), use_container_width=True, hide_index=True)

        with col_r:
            st.subheader("Peeking 问题 vs O'Brien-Fleming 序贯检验（2,000次 A/A 模拟）")
            pk = data["peeking"]
            fig_pk = go.Figure()
            fig_pk.add_trace(go.Scatter(x=pk["day"], y=100 * pk["naive_cumulative_fpr"], mode="lines+markers", name="每日偷看 (z>1.96)", line=dict(color="#DC2626", width=2.5)))
            fig_pk.add_trace(go.Scatter(x=pk["day"], y=100 * pk["obf_cumulative_fpr"], mode="lines+markers", name="O'Brien-Fleming 序贯边界", line=dict(color="#059669", width=2.5)))
            fig_pk.add_hline(y=5.0, line_dash="dot", annotation_text="名义 α=5%")
            fig_pk.update_layout(xaxis_title="实验天数", yaxis_title="累计假阳性率 (%)", height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_pk, use_container_width=True)

        st.divider()
        st.subheader("交互式样本量与 CUPED 功效计算器")
        sc1, sc2, sc3, sc4 = st.columns(4)
        std_val = sc1.number_input("指标标准差 σ (RMB)", min_value=5.0, max_value=300.0, value=68.0, step=2.0)
        mde_val = sc2.number_input("最小可检测效应 MDE (RMB)", min_value=0.5, max_value=20.0, value=2.5, step=0.5)
        power_val = sc3.slider("统计功效 Power (1-β)", 0.70, 0.95, 0.80, 0.05)
        vr_val = sc4.slider("CUPED 方差缩减率 (%)", 0, 80, int(round(summary["ab_testing"]["cuped_gmv"]["variance_reduction_pct"])), 5)

        n_raw = compute_sample_size_continuous(std_val, mde_val, 0.05, power_val, 0.0)
        n_cuped = compute_sample_size_continuous(std_val, mde_val, 0.05, power_val, vr_val / 100.0)
        r1, r2, r3 = st.columns(3)
        r1.metric("传统方法每组所需样本量", f"{n_raw:,}")
        r2.metric("CUPED 加速后每组所需样本量", f"{n_cuped:,}")
        r3.metric("节省流量 / 缩短实验周期", f"{100*(1 - n_cuped/n_raw):.1f}%")

    # ---------------- TAB 3: OBSERVATIONAL CAUSAL & DID ----------------
    with tab3:
        st.subheader("场景 A：非随机 VIP 权益观测因果推断（Naive vs PSM vs IPW vs AIPW）")
        st.dataframe(data["obs_summary"], use_container_width=True, hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            bal = data["obs_balance"].sort_values("abs_smd_before")
            fig_love = go.Figure()
            fig_love.add_trace(go.Scatter(x=bal["abs_smd_before"], y=bal["covariate"], mode="markers", name="匹配前 (Raw)", marker=dict(color="#DC2626", size=10, symbol="x")))
            fig_love.add_trace(go.Scatter(x=bal["abs_smd_psm"], y=bal["covariate"], mode="markers", name="PSM 匹配后", marker=dict(color="#F59E0B", size=9, symbol="square")))
            fig_love.add_trace(go.Scatter(x=bal["abs_smd_ipw"], y=bal["covariate"], mode="markers", name="IPW 加权后", marker=dict(color="#059669", size=9)))
            fig_love.add_vline(x=0.10, line_dash="dash", annotation_text="|SMD|=0.10")
            fig_love.update_layout(title="Love Plot：协变量平衡性检验", xaxis_title="|SMD|", height=380)
            st.plotly_chart(fig_love, use_container_width=True)

        with c_right:
            es = data["did_es"]
            fig_es = go.Figure()
            fig_es.add_trace(go.Scatter(x=es["event_time"], y=es["ci_high"], mode="lines", line=dict(width=0), showlegend=False))
            fig_es.add_trace(go.Scatter(x=es["event_time"], y=es["ci_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(37,99,235,0.18)", name="95% 聚类稳健置信区间"))
            fig_es.add_trace(go.Scatter(x=es["event_time"], y=es["coef"], mode="lines+markers", name="事件研究动态效应", line=dict(color="#1D4ED8", width=2.2)))
            fig_es.add_hline(y=0, line_color="#475569")
            fig_es.add_vline(x=-0.5, line_dash="dash", line_color="#DC2626", annotation_text="补贴上线")
            fig_es.update_layout(title="场景 B：DID 事件研究与平行趋势检验", xaxis_title="相对上线天数", yaxis_title="日均 ARPU 效应 (RMB)", height=380)
            st.plotly_chart(fig_es, use_container_width=True)

    # ---------------- TAB 4: UPLIFT & INTERACTIVE ROI SIMULATOR ----------------
    with tab4:
        st.subheader("交互式精准发券 ROI 策略模拟器（基于样本外 DR-Learner 预测分）")
        sim1, sim2, sim3 = st.columns(3)
        target_pct = sim1.slider("定向触达比例 (Top K% 高 Uplift 人群)", 5, 100, int(summary["uplift_policy"]["best_policy"]["target_pct"]), 5)
        margin_pct = sim2.slider("平台综合毛利率 (%)", 20, 50, 35, 1)
        voucher_scale = sim3.slider("补贴成本系数 (1.0 = 当前 ¥10 券方案)", 0.5, 1.5, 1.0, 0.1)

        scored = data["test_scored"].sort_values("pred_cate_dr", ascending=False).reset_index(drop=True)
        k = int(round((target_pct / 100.0) * len(scored)))
        sub = scored.iloc[:k]
        sub_t = sub[sub["treatment"] == 1]
        sub_c = sub[sub["treatment"] == 0]
        scale = 100_000.0 / len(scored)

        gmv_lift_u = float(sub_t["post_gmv"].mean() - sub_c["post_gmv"].mean())
        cost_u = float(sub_t["coupon_cost"].mean()) * voucher_scale
        profit_lift_u = (margin_pct / 100.0) * gmv_lift_u - cost_u
        unsub_lift_u = float(sub_t["unsubscribed"].mean() - sub_c["unsubscribed"].mean())

        targeted_100k = int(round(k * scale))
        tot_gmv = gmv_lift_u * targeted_100k
        tot_cost = cost_u * targeted_100k
        tot_profit = profit_lift_u * targeted_100k
        gmv_roi = tot_gmv / tot_cost if tot_cost > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("增量 GMV (每10万用户)", f"¥{tot_gmv/1e4:.1f}万")
        m2.metric("补贴预算消耗", f"¥{tot_cost/1e4:.1f}万")
        m3.metric("增量净利润", f"¥{tot_profit/1e4:+.1f}万", f"GMV ROI = {gmv_roi:.2f}x")
        m4.metric("新增退订人数 (护栏)", f"{unsub_lift_u * targeted_100k:.0f} 人")

        u_left, u_right = st.columns(2)
        with u_left:
            q_dr, q_t, q_nv = data["qini_dr"], data["qini_t"], data["qini_naive"]
            fig_q = go.Figure()
            fig_q.add_trace(go.Scatter(x=100 * q_dr["fraction"], y=q_dr["incremental_gain"] / 1e4, mode="lines+markers", name="DR-Learner", line=dict(color="#059669", width=2.5)))
            fig_q.add_trace(go.Scatter(x=100 * q_t["fraction"], y=q_t["incremental_gain"] / 1e4, mode="lines", name="T-Learner", line=dict(color="#2563EB", dash="dash")))
            fig_q.add_trace(go.Scatter(x=100 * q_nv["fraction"], y=q_nv["incremental_gain"] / 1e4, mode="lines", name="传统高价值定向 (反面教材)", line=dict(color="#DC2626", dash="dot")))
            fig_q.add_trace(go.Scatter(x=100 * q_dr["fraction"], y=q_dr["random_gain"] / 1e4, mode="lines", name="随机发券", line=dict(color="#64748B", dash="dash")))
            fig_q.update_layout(title="样本外 Qini 曲线（累计增量净利润）", xaxis_title="定向人群比例 (%)", yaxis_title="累计增量净利润 (万元 / 10万用户)", height=390)
            st.plotly_chart(fig_q, use_container_width=True)

        with u_right:
            dec = data["deciles"]
            fig_d = px.bar(
                dec,
                x="decile",
                y="actual_profit_uplift",
                color=dec["actual_profit_uplift"] > 0,
                color_discrete_map={True: "#059669", False: "#DC2626"},
                title="DR-Learner 十分位样本外真实净利润 Uplift 校准",
                labels={"decile": "预测 Uplift 十分位 (1=最高敏感, 10=VIP自然转化)", "actual_profit_uplift": "人均净利润增量 (RMB)"},
            )
            fig_d.update_layout(showlegend=False, height=390)
            st.plotly_chart(fig_d, use_container_width=True)


if __name__ == "__main__":
    main()
