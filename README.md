# 📊 电商增长策略：A/B实验平台与因果推断决策系统 (`ab-causal-growth-lab`)

> **面向互联网数据分析 / 商业分析 / 策略分析 / 应用统计岗位的端到端实战项目**  
> 完整覆盖：**DuckDB SQL 指标层 → A/B 实验设计与 CUPED 方差缩减 → 观测因果推断（PSM / IPW / AIPW / TWFE-DID）→ 双重机器学习（DML）与 Uplift 精准发券 ROI 策略优化 → Streamlit 交互式决策看板**。

---

## 🎯 核心业务背景与痛点

电商/内容平台在开展「会员满减券补贴 + 推送触达」与「区域即时配送补贴」增长活动时，面临三个典型的统计学与商业决策难题：

1. **全量发券的“增收不增利”陷阱**：在 10 万用户的 14 天线上 A/B 实验中，全量发券虽然显著拉动人均 GMV（**+¥6.32，+26.4%**）与转化率（**+3.33 pp**），但综合毛利扣除补贴后，**人均净利润增幅仅为 +¥0.07（p = 0.68，统计不显著）**，同时护栏指标（推送退订率）显著恶化 **+25.9%**。
2. **无随机实验场景下的严重选择偏差**：针对历史已全量/自主领取的「VIP 包邮+月度券」权益，活跃高价值用户更倾向主动领取，直接对比导致 30 天 GMV 效应被高估 **+369%**（朴素估计 +¥131.42 vs 真实因果效应 +¥28.00）。
3. **区域灰度上线的面板因果识别**：针对 40 个城市、28 天的区域即时配送补贴试点，存在城市个体异质性、周末季节性以及城市内序列相关，需用双向固定效应 DID、事件研究与安慰剂检验严谨评估增量。

---

## 🏆 核心量化成果（均由 `run_all.py` 端到端复现）

| 分析模块 | 核心统计方法 | 关键量化结果 |
| :--- | :--- | :--- |
| **A/B 实验方差缩减** | SRM 切片诊断、Delta Method、CUPED、Lin's 回归调整、DML、BH-FDR、OBF 序贯检验 | CUPED 实现 **62.06%** 方差缩减（等效样本量 **×2.64**）；Lin's 多协变量调整达 **64.17%**；2,000 次 A/A 模拟证明每日偷看使假阳性率膨胀至 **23.25%**，OBF 序贯边界控制在 **5.90%** |
| **观测数据因果去偏** | 1:1 卡尺 PSM（Love Plot 平衡检验）、Hajek IPW、交叉拟合 AIPW（双重稳健） | 消除 +¥103.42 选择偏差；AIPW 估计值为 **+¥27.71 (SE=0.51)**，95% CI `[26.72, 28.71]` 精准覆盖真实 ATE（+¥28.00），标准误较 IPW 缩小 **76%** |
| **面板准实验 DID** | 双向固定效应 TWFE（城市聚类稳健标准误）、事件研究平行趋势 F 检验、时间/置换安慰剂检验 | 估计日均 ARPU 净提升 **+¥6.98 (SE=0.33, p<1e-90)**；事前平行趋势联合 F 检验 **p=0.571**；时间安慰剂 **p=0.607**；200 次随机置换检验 **p=0.000** |
| **Uplift 精准策略优化** | 样本外 DR-Learner / T-Learner、Qini 曲线 & AUUC、毛利-预算约束策略仿真 | DR-Learner 样本外 Qini 系数 **0.6735**（显著优于 T-Learner 的 0.5475 与传统高价值定向的 -0.0643）；定向触达 **Top 60%** 人群使每 10 万用户**增量净利润提升 +592%（¥1.46万 → ¥10.07万）**，**节省 44.1% 补贴预算**，**保留 95.8% 增量 GMV**，**GMV ROI 从 3.05x 提升至 5.22x**，**减少 58.1% 退订流失** |

---

## 📈 核心可视化成果预览

### 1. A/B 实验方差缩减与 Peeking 序贯检验仿真
![CUPED and Peeking](reports/figures/01_cuped_and_peeking.png)

### 2. 观测因果去偏对比（Naive vs PSM / IPW / AIPW）与 Love Plot
![Observational Causal](reports/figures/02_observational_causal_comparison.png)

### 3. 面板 DID 事件研究（平行趋势）与随机置换安慰剂检验
![DID Event Study](reports/figures/03_did_event_study_and_placebo.png)

### 4. 样本外 Qini 曲线、十分位校准与 ROI 预算最优边界
![Uplift Qini](reports/figures/04_uplift_qini_and_deciles.png)
![ROI Policy Frontier](reports/figures/05_roi_policy_frontier.png)

---

## 🗂️ 项目工程结构

```text
ab-causal-growth-lab/
├── data/                         # 自动生成的 Parquet 数据集（RCT / 观测数据 / 城市面板）
├── sql/                          # DuckDB 生产级 SQL 指标与漏斗分析脚本
│   ├── 01_ab_metrics_funnel.sql  # 漏斗转化、比率指标、单位经济与护栏汇总
│   ├── 02_segment_diagnostics.sql# 人群异质性与 VIP 自然转化亏损诊断
│   └── 03_did_panel_summary.sql  # 2x2 DID 面板汇总
├── src/
│   ├── data_generator.py         # 可复现业务数据生成引擎（含异质性效应、选择偏差、AR1面板）
│   ├── sql_layer.py              # DuckDB SQL 执行层
│   ├── ab_testing.py             # SRM/平衡性/Delta Method/CUPED/Lin回归/FDR/OBF序贯仿真
│   ├── causal_inference.py       # PSM/IPW/交叉拟合AIPW/TWFE-DID/事件研究/安慰剂检验
│   ├── uplift_dml.py             # Robinson DML/DR-Learner/T-Learner/Qini/ROI策略仿真
│   └── visualization.py          # 出版级 Matplotlib 图表生成
├── app/
│   └── dashboard.py              # Streamlit + Plotly 交互式决策与预算 ROI 模拟看板
├── reports/
│   ├── EXECUTIVE_REPORT.md       # 完整业务与统计分析报告
│   ├── pipeline_summary.json     # 全流程量化指标 JSON
│   └── figures/                  # 5 张高分辨率分析图
├── docs/
│   └── RESUME_AND_INTERVIEW_GUIDE.md  # STAR 简历写法 + 12 道高频统计/业务面试深度拆解
├── tests/
│   └── test_statistical_engines.py    # 6 项核心统计性质自动化单元测试 (pytest)
├── run_all.py                    # 一键复现全流程脚本
└── requirements.txt
```

---

## 🚀 快速运行

```bash
# 1. 激活虚拟环境（或安装依赖）
source .venv/bin/activate

# 2. 一键运行全流程（生成数据 → SQL → A/B与CUPED → PSM/AIPW/DID → DML/Uplift → 出图）
python run_all.py

# 3. 运行 6 项核心统计单元测试
pytest -v

# 4. 启动交互式决策看板（支持面试现场演示 CUPED 功效计算器与 Uplift ROI 模拟器）
streamlit run app/dashboard.py
```
