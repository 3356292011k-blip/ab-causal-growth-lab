-- 03_did_panel_summary.sql
-- Pre/Post 2x2 Difference-in-Differences table computed directly in SQL
WITH cell_means AS (
    SELECT
        treat_group,
        post,
        COUNT(DISTINCT city_id) AS n_cities,
        COUNT(*) AS city_days,
        AVG(arpu) AS mean_arpu,
        SUM(total_gmv) / SUM(dau) AS weighted_arpu
    FROM read_parquet('did_city_panel.parquet')
    GROUP BY treat_group, post
)
SELECT
    CASE WHEN treat_group = 1 THEN 'Treated Cities' ELSE 'Control Cities' END AS city_group,
    ROUND(MAX(CASE WHEN post = 0 THEN mean_arpu END), 3) AS pre_arpu,
    ROUND(MAX(CASE WHEN post = 1 THEN mean_arpu END), 3) AS post_arpu,
    ROUND(
        MAX(CASE WHEN post = 1 THEN mean_arpu END)
        - MAX(CASE WHEN post = 0 THEN mean_arpu END),
        3
    ) AS post_minus_pre
FROM cell_means
GROUP BY treat_group
ORDER BY treat_group DESC;
