-- 02_segment_diagnostics.sql
-- Heterogeneous treatment performance by VIP status & price-sensitivity tier
-- Demonstrates why blanket couponing destroys margin on high-VIP "Sure Things"
WITH bucketed AS (
    SELECT
        *,
        CASE
            WHEN is_vip = 1 THEN 'VIP (Sure-Thing Risk)'
            WHEN pre_coupon_usage_rate >= 0.55 THEN 'Non-VIP High Price-Sensitive'
            WHEN pre_coupon_usage_rate >= 0.30 THEN 'Non-VIP Mid Price-Sensitive'
            ELSE 'Non-VIP Low Price-Sensitive'
        END AS user_segment
    FROM read_parquet('ab_experiment_users.parquet')
),
agg AS (
    SELECT
        user_segment,
        treatment,
        COUNT(*) AS n_users,
        AVG(converted) AS cvr,
        AVG(post_gmv) AS gmv_per_user,
        AVG(coupon_cost) AS cost_per_user,
        AVG(net_profit) AS profit_per_user,
        AVG(unsubscribed) AS unsub_rate
    FROM bucketed
    GROUP BY user_segment, treatment
)
SELECT
    t.user_segment,
    t.n_users + c.n_users AS total_users,
    ROUND(100.0 * (t.cvr - c.cvr), 2) AS cvr_lift_pp,
    ROUND(t.gmv_per_user - c.gmv_per_user, 2) AS gmv_lift_rmb,
    ROUND(t.cost_per_user, 2) AS subsidy_cost_rmb,
    ROUND(t.profit_per_user - c.profit_per_user, 2) AS net_profit_lift_rmb,
    ROUND((t.gmv_per_user - c.gmv_per_user) / NULLIF(t.cost_per_user, 0), 2) AS gmv_roi,
    ROUND(100.0 * (t.unsub_rate - c.unsub_rate), 3) AS unsub_lift_pp
FROM agg t
JOIN agg c
  ON t.user_segment = c.user_segment
 AND t.treatment = 1
 AND c.treatment = 0
ORDER BY net_profit_lift_rmb DESC;
