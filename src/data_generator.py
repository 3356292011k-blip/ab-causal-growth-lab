"""
Realistic Data Generating Process (DGP) for the E-commerce Growth Analytics Lab.

Generates three complementary datasets with realistic user heterogeneity,
right-skewed GMV distributions, selection bias, and panel dynamics:
1. ab_experiment_users.parquet  (N=100,000): 14-day RCT for targeted member coupons
2. observational_vip_perk.parquet (N=50,000): Observational VIP perk opt-in with confounding
3. did_city_panel.parquet (40 cities x 28 days): Regional rollout panel for DID & Event Study
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_ab_experiment(n: int = 100_000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 14-day RCT user-level dataset plus an SRM-corrupted diagnostic sample."""
    rng = np.random.default_rng(seed)

    user_id = np.arange(1, n + 1)
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.28, 0.42, 0.30])
    device_os = rng.choice(["iOS", "Android"], size=n, p=[0.42, 0.58])
    age_group = rng.choice(["18-24", "25-34", "35-44", "45+"], size=n, p=[0.22, 0.43, 0.23, 0.12])
    user_tenure_days = np.round(rng.gamma(shape=2.2, scale=140.0, size=n)).astype(int) + 7
    is_vip = (rng.random(n) < sigmoid(-1.9 + 0.0022 * user_tenure_days - 0.35 * (city_tier - 1))).astype(int)

    # Latent user engagement & price sensitivity
    latent_activity = rng.normal(0.0, 1.0, size=n) + 0.55 * is_vip - 0.18 * (city_tier - 2)
    price_sensitivity = np.clip(
        rng.beta(2.2, 2.5, size=n) - 0.18 * is_vip + 0.08 * (city_tier == 3),
        0.02,
        0.98,
    )

    # Pre-experiment 14-day metrics
    pre_active_days = np.clip(
        rng.poisson(lam=np.exp(0.95 + 0.55 * latent_activity)), 0, 14
    )
    pre_impressions = np.maximum(
        0,
        rng.negative_binomial(
            n=3,
            p=3.0 / (3.0 + np.exp(2.2 + 0.65 * latent_activity + 0.10 * pre_active_days)),
        ),
    )
    pre_ctr_prob = sigmoid(-2.55 + 0.25 * latent_activity + 0.15 * is_vip)
    pre_clicks = rng.binomial(pre_impressions, pre_ctr_prob)

    pre_conv_prob = sigmoid(-1.45 + 0.75 * latent_activity + 0.35 * is_vip)
    pre_orders = rng.binomial(np.maximum(pre_active_days, 1), pre_conv_prob * 0.38)
    pre_aov = np.exp(4.25 + 0.28 * latent_activity + 0.22 * is_vip - 0.10 * (city_tier - 1) + rng.normal(0, 0.32, n))
    pre_gmv = np.where(pre_orders > 0, pre_orders * pre_aov, 0.0)
    pre_gmv = np.round(pre_gmv, 2)

    # Randomized 50/50 treatment assignment
    treatment = rng.binomial(1, 0.5, size=n)

    # Heterogeneous treatment effects (CATE)
    # Persuadables: moderate activity + high price sensitivity + non-VIP
    persuadable_score = (
        1.5 * price_sensitivity
        + 0.65 * np.exp(-0.5 * ((latent_activity - 0.1) / 0.85) ** 2)
        - 0.85 * is_vip
        - 0.45 * (pre_active_days == 0).astype(float)
    )
    # Realistic e-commerce conversion (~20% baseline -> ~23.5% treated)
    base_conv_logit = -1.65 + 0.72 * latent_activity + 0.42 * is_vip + 0.0022 * np.minimum(pre_gmv, 800)
    base_conv_p0 = sigmoid(base_conv_logit)
    treat_conv_lift_logit = np.clip(0.32 * persuadable_score - 0.10, -0.02, 0.55)
    base_conv_p1 = sigmoid(base_conv_logit + treat_conv_lift_logit)

    # Organic conversion & GMV (strongly correlated with pre_gmv -> ~45%-55% CUPED VR)
    u_conv = rng.random(n)
    conv_0 = (u_conv < base_conv_p0).astype(int)
    conv_1 = (u_conv < base_conv_p1).astype(int)
    converted = np.where(treatment == 1, conv_1, conv_0)

    noise_gmv = rng.normal(0.0, 1.0, size=n)
    base_basket = np.exp(4.25 + 0.24 * latent_activity + 0.20 * is_vip - 0.08 * (city_tier - 1) + 0.24 * noise_gmv)
    # Strong pre-post persistence on spend for converters + organic spend correlated with pre_gmv
    organic_gmv = np.where(
        conv_0 == 1,
        0.58 * pre_gmv + 0.55 * base_basket,
        0.0,
    )
    # True individual GMV treatment effect (CATE):
    # (1) extensive margin: newly converted users (conv_1 == 1 & conv_0 == 0) spend base_basket
    # (2) intensive margin: persuadable existing buyers add basket size; VIPs add near zero
    intensive_lift = np.maximum(0.0, 22.0 * persuadable_score - 12.0 * is_vip)
    inc_gmv_if_treated = np.where(
        (conv_1 == 1) & (conv_0 == 0),
        0.50 * pre_gmv + 0.72 * base_basket,
        np.where(conv_1 == 1, intensive_lift * np.exp(0.15 * noise_gmv), 0.0),
    )
    # Expected true CATE for offline oracle benchmarking
    true_cate_gmv = (
        np.maximum(0.0, base_conv_p1 - base_conv_p0) * (0.50 * pre_gmv + 0.72 * np.exp(4.25 + 0.24 * latent_activity + 0.20 * is_vip - 0.08 * (city_tier - 1)))
        + base_conv_p0 * intensive_lift
    )

    post_gmv = np.where(treatment == 1, organic_gmv + inc_gmv_if_treated, organic_gmv)
    post_gmv = np.round(np.maximum(0.0, post_gmv), 2)

    # Post orders, impressions, clicks (for ratio metrics: CTR & AOV)
    post_orders = np.where(
        converted == 1,
        np.maximum(1, np.round(post_gmv / np.maximum(pre_aov, 40.0)).astype(int)),
        0,
    )
    post_impressions = np.maximum(
        1,
        np.round(0.65 * pre_impressions + rng.negative_binomial(3, 3.0 / (3.0 + np.exp(1.6 + 0.5 * latent_activity)))).astype(int),
    )
    post_ctr_p = sigmoid(-2.52 + 0.24 * latent_activity + 0.14 * is_vip + 0.065 * treatment)
    post_clicks = rng.binomial(post_impressions, post_ctr_p)

    # Subsidy cost: ¥10 voucher redeemed by treated users who convert + ¥0.50 push/ops cost per treated user
    redeem_prob = np.where(treatment == 1, np.clip(0.48 + 0.38 * is_vip + 0.14 * price_sensitivity, 0, 0.98), 0.0)
    redeemed = ((treatment == 1) & (converted == 1) & (rng.random(n) < redeem_prob)).astype(int)
    coupon_cost = np.where(treatment == 1, 0.50 + 10.0 * redeemed, 0.0)

    gross_margin_rate = 0.35
    net_profit = np.round(gross_margin_rate * post_gmv - coupon_cost, 2)
    true_expected_cost = 0.50 + 10.0 * base_conv_p1 * np.clip(0.48 + 0.38 * is_vip + 0.14 * price_sensitivity, 0, 0.98)
    true_cate_profit = np.round(gross_margin_rate * true_cate_gmv - true_expected_cost, 2)

    # Guardrail metric: push notification unsubscribe (slightly higher for Sleeping Dogs: iOS VIPs)
    unsub_logit = -4.3 + 0.25 * (device_os == "iOS") + treatment * (0.18 + 0.45 * is_vip * (device_os == "iOS"))
    unsubscribed = rng.binomial(1, sigmoid(unsub_logit))

    df = pd.DataFrame(
        {
            "user_id": user_id,
            "city_tier": city_tier,
            "device_os": device_os,
            "age_group": age_group,
            "user_tenure_days": user_tenure_days,
            "is_vip": is_vip,
            "pre_coupon_usage_rate": np.round(price_sensitivity, 4),
            "pre_active_days": pre_active_days,
            "pre_impressions": pre_impressions,
            "pre_clicks": pre_clicks,
            "pre_orders": pre_orders,
            "pre_gmv": pre_gmv,
            "treatment": treatment,
            "post_impressions": post_impressions,
            "post_clicks": post_clicks,
            "post_orders": post_orders,
            "converted": converted,
            "post_gmv": post_gmv,
            "coupon_redeemed": redeemed,
            "coupon_cost": np.round(coupon_cost, 2),
            "net_profit": net_profit,
            "unsubscribed": unsubscribed,
            "true_cate_gmv": np.round(true_cate_gmv, 2),
            "true_cate_profit": true_cate_profit,
        }
    )

    # Generate a diagnostic SRM-corrupted log (simulates 3.2% Android treatment logging drop bug)
    drop_mask = (df["treatment"] == 1) & (df["device_os"] == "Android") & (rng.random(n) < 0.032)
    df_srm_bug = df.loc[~drop_mask, ["user_id", "city_tier", "device_os", "treatment"]].copy()

    return df, df_srm_bug


def generate_observational_vip_perk(n: int = 50_000, seed: int = 108) -> pd.DataFrame:
    """
    Generate observational dataset for non-randomized 'VIP Free-Shipping + Voucher' opt-in.
    Strong confounding by pre_gmv, pre_active_days, tenure, and city_tier.
    True ATE on 30-day GMV = +28.0 RMB.
    """
    rng = np.random.default_rng(seed)

    user_id = np.arange(1, n + 1)
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.30, 0.42, 0.28])
    device_os = rng.choice(["iOS", "Android"], size=n, p=[0.44, 0.56])
    user_tenure_days = np.round(rng.gamma(shape=2.4, scale=150.0, size=n)).astype(int) + 14

    latent_value = rng.normal(0.0, 1.0, size=n) - 0.25 * (city_tier - 2) + 0.20 * (device_os == "iOS")
    pre_active_days = np.clip(rng.poisson(lam=np.exp(1.2 + 0.48 * latent_value)), 0, 30)
    pre_orders = np.maximum(0, rng.poisson(lam=np.exp(0.4 + 0.55 * latent_value)))
    pre_gmv = np.round(
        np.where(
            pre_orders > 0,
            pre_orders * np.exp(4.35 + 0.25 * latent_value + rng.normal(0, 0.28, n)),
            0.0,
        ),
        2,
    )
    pre_log_gmv = np.log1p(pre_gmv)

    # Strong selection into treatment based on observed covariates (confounding!)
    propensity_logit = (
        -2.35
        + 0.42 * pre_log_gmv
        + 0.075 * pre_active_days
        + 0.0014 * np.minimum(user_tenure_days, 800)
        - 0.35 * (city_tier - 1)
        + 0.22 * (device_os == "iOS")
    )
    true_propensity = np.clip(sigmoid(propensity_logit), 0.04, 0.92)
    opted_in = rng.binomial(1, true_propensity)

    # True ATE = 28.0 (with slight heterogeneity centered at 28.0)
    het = 4.0 * (pre_log_gmv - pre_log_gmv.mean()) / (pre_log_gmv.std() + 1e-6)
    true_ite = 28.0 + het

    # Outcome depends strongly on the SAME confounders
    y0 = (
        18.0
        + 0.62 * pre_gmv
        + 6.5 * pre_active_days
        + 0.04 * np.minimum(user_tenure_days, 800)
        - 12.0 * (city_tier - 1)
        + 9.0 * (device_os == "iOS")
        + rng.normal(0.0, 38.0, size=n)
    )
    post_gmv_30d = np.round(np.maximum(0.0, y0 + opted_in * true_ite), 2)

    return pd.DataFrame(
        {
            "user_id": user_id,
            "city_tier": city_tier,
            "device_os": device_os,
            "user_tenure_days": user_tenure_days,
            "pre_active_days": pre_active_days,
            "pre_orders": pre_orders,
            "pre_gmv": pre_gmv,
            "opted_in": opted_in,
            "post_gmv_30d": post_gmv_30d,
            "true_propensity": np.round(true_propensity, 4),
            "true_ite": np.round(true_ite, 2),
        }
    )


def generate_did_city_panel(n_cities: int = 40, n_days: int = 28, treat_day: int = 15, seed: int = 77) -> pd.DataFrame:
    """
    Generate 40 cities x 28 days panel for Difference-in-Differences (DID) & Event Study.
    16 treated cities receive 'Instant Delivery Subsidy' starting on day 15 (event_time = 0).
    Parallel trends hold strictly in pre-period (days 1..14).
    """
    rng = np.random.default_rng(seed)
    n_treated = 16

    city_ids = [f"C{i:02d}" for i in range(1, n_cities + 1)]
    city_tiers = rng.choice([1, 2, 3], size=n_cities, p=[0.25, 0.45, 0.30])
    # Treated cities have higher baseline GMV (level difference is fine for DID!)
    treated_cities = set(city_ids[:n_treated])

    city_fe = {
        cid: (62.0 if cid in treated_cities else 49.0) - 4.5 * (tier - 1) + rng.normal(0, 4.0)
        for cid, tier in zip(city_ids, city_tiers)
    }
    city_tier_map = dict(zip(city_ids, city_tiers))

    # Day fixed effects: gentle upward trend + weekend bump
    days = np.arange(1, n_days + 1)
    day_fe = {
        int(d): 0.22 * d + (5.8 if d % 7 in (6, 0) else 0.0) + rng.normal(0, 0.9)
        for d in days
    }

    # Dynamic true treatment effect path for event_time >= 0 (average post ATT = 6.50)
    # 14 post days: ramp up over first 3 days then stabilize around 7.0
    dynamic_effects = {
        0: 3.8,
        1: 4.9,
        2: 5.8,
        3: 6.4,
        4: 6.8,
        5: 7.0,
        6: 7.1,
        7: 7.1,
        8: 7.2,
        9: 7.2,
        10: 7.1,
        11: 7.0,
        12: 6.9,
        13: 6.7,
    }

    rows = []
    for cid in city_ids:
        is_treat_city = int(cid in treated_cities)
        ar_shock = 0.0
        base_dau = int(rng.integers(4000, 18000))
        for d in days:
            d_int = int(d)
            event_time = d_int - treat_day
            post = int(d_int >= treat_day)
            # Autocorrelated city-day shock (justifies cluster-robust SE at city level!)
            ar_shock = 0.45 * ar_shock + rng.normal(0, 1.45)
            true_att = dynamic_effects[event_time] if (is_treat_city == 1 and post == 1) else 0.0
            arpu = city_fe[cid] + day_fe[d_int] + true_att + ar_shock
            dau = int(base_dau * (1.0 + 0.08 * (d_int % 7 in (6, 0)) + rng.normal(0, 0.02)))
            rows.append(
                {
                    "city_id": cid,
                    "city_tier": int(city_tier_map[cid]),
                    "day": d_int,
                    "event_time": event_time,
                    "treat_group": is_treat_city,
                    "post": post,
                    "did_treat": is_treat_city * post,
                    "dau": dau,
                    "arpu": round(float(arpu), 3),
                    "total_gmv": round(float(arpu * dau), 2),
                    "true_att": round(float(true_att), 3),
                }
            )

    return pd.DataFrame(rows)


def generate_all_datasets(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    ab_df, ab_srm_df = generate_ab_experiment()
    obs_df = generate_observational_vip_perk()
    did_df = generate_did_city_panel()

    ab_df.to_parquet(data_dir / "ab_experiment_users.parquet", index=False)
    ab_srm_df.to_parquet(data_dir / "ab_srm_bug_sample.parquet", index=False)
    obs_df.to_parquet(data_dir / "observational_vip_perk.parquet", index=False)
    did_df.to_parquet(data_dir / "did_city_panel.parquet", index=False)

    print(f"[Data] ab_experiment_users: {ab_df.shape}")
    print(f"[Data] ab_srm_bug_sample:   {ab_srm_df.shape}")
    print(f"[Data] observational_vip:   {obs_df.shape}")
    print(f"[Data] did_city_panel:      {did_df.shape}")


if __name__ == "__main__":
    generate_all_datasets(Path(__file__).resolve().parents[1] / "data")
