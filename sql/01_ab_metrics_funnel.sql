-- 01_ab_metrics_funnel.sql
-- Core A/B experiment funnel, ratio metrics, unit economics, and guardrail summary
WITH base AS (
    SELECT
        treatment,
        COUNT(*) AS users,
        SUM(post_impressions) AS total_impressions,
        SUM(post_clicks) AS total_clicks,
        SUM(converted) AS converted_users,
        SUM(post_orders) AS total_orders,
        SUM(post_gmv) AS total_gmv,
        SUM(coupon_redeemed) AS redeemed_users,
        SUM(coupon_cost) AS total_subsidy_cost,
        SUM(net_profit) AS total_net_profit,
        SUM(unsubscribed) AS unsubscribed_users,
        AVG(pre_gmv) AS avg_pre_gmv,
        AVG(post_gmv) AS avg_post_gmv,
        AVG(net_profit) AS avg_net_profit
    FROM read_parquet('ab_experiment_users.parquet')
    GROUP BY treatment
)
SELECT
    CASE WHEN treatment = 1 THEN 'Treatment (Coupon)' ELSE 'Control' END AS arm,
    users,
    ROUND(100.0 * users / SUM(users) OVER (), 3) AS traffic_share_pct,
    ROUND(100.0 * total_clicks / NULLIF(total_impressions, 0), 4) AS ctr_pct,
    ROUND(100.0 * converted_users / users, 4) AS conversion_rate_pct,
    ROUND(total_gmv / NULLIF(total_orders, 0), 2) AS aov_rmb,
    ROUND(avg_pre_gmv, 2) AS avg_pre_gmv_rmb,
    ROUND(avg_post_gmv, 2) AS avg_post_gmv_rmb,
    ROUND(total_subsidy_cost / users, 2) AS avg_subsidy_cost_rmb,
    ROUND(avg_net_profit, 2) AS avg_net_profit_rmb,
    ROUND(100.0 * unsubscribed_users / users, 4) AS unsubscribe_rate_pct
FROM base
ORDER BY treatment;
