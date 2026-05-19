import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────

CHANNELS = {
    "google_ads":  {"sessions": 4500, "cvr": 0.022, "aov": 850,  "monthly_spend": 25000, "ltv_90d": 1100},
    "instagram":   {"sessions": 3200, "cvr": 0.031, "aov": 780,  "monthly_spend": 15000, "ltv_90d": 1600},
    "influencer":  {"sessions": 1100, "cvr": 0.052, "aov": 920,  "monthly_spend": 10000, "ltv_90d": 2800},
    "organic":     {"sessions": 2800, "cvr": 0.018, "aov": 720,  "monthly_spend": 0,     "ltv_90d": 1900},
    "direct":      {"sessions": 900,  "cvr": 0.071, "aov": 1050, "monthly_spend": 0,     "ltv_90d": 2200},
}

MONTHS = 6
START_DATE = datetime(2024, 12, 1)


# ─────────────────────────────────────────────────────────────
#  1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────────────────────

def generate_sessions(months=MONTHS):
    rows = []
    for m in range(months):
        month_start = START_DATE + timedelta(days=30 * m)
        for channel, cfg in CHANNELS.items():
            n = int(cfg["sessions"] * np.random.uniform(0.85, 1.15))
            for _ in range(n):
                day_offset = np.random.randint(0, 28)
                session_time = month_start + timedelta(
                    days=day_offset,
                    hours=np.random.randint(6, 23),
                    minutes=np.random.randint(0, 59)
                )
                rows.append({
                    "session_id": f"s_{len(rows):07d}",
                    "user_id": f"u_{np.random.randint(1, 8000):06d}",
                    "session_time": session_time,
                    "channel": channel,
                    "month": session_time.strftime("%Y-%m"),
                    "device": np.random.choice(["mobile", "desktop", "tablet"], p=[0.62, 0.30, 0.08]),
                })
    return pd.DataFrame(rows)


def generate_orders(sessions_df):
    orders = []
    for _, sess in sessions_df.iterrows():
        cfg = CHANNELS[sess["channel"]]
        if np.random.random() < cfg["cvr"]:
            aov = cfg["aov"] * np.random.uniform(0.6, 1.8)
            orders.append({
                "order_id":    f"o_{len(orders):06d}",
                "session_id":  sess["session_id"],
                "user_id":     sess["user_id"],
                "channel":     sess["channel"],
                "order_date":  sess["session_time"].date(),
                "month":       sess["month"],
                "revenue":     round(aov, 2),
            })
    return pd.DataFrame(orders)


def generate_spend():
    rows = []
    for m in range(MONTHS):
        month_str = (START_DATE + timedelta(days=30 * m)).strftime("%Y-%m")
        for channel, cfg in CHANNELS.items():
            if cfg["monthly_spend"] > 0:
                rows.append({
                    "month":     month_str,
                    "channel":   channel,
                    "spend_inr": round(cfg["monthly_spend"] * np.random.uniform(0.9, 1.1), 2),
                })
    return pd.DataFrame(rows)


print("Generating synthetic data...")
sessions = generate_sessions()
orders   = generate_orders(sessions)
spend    = generate_spend()
print(f"  {len(sessions):,} sessions  |  {len(orders):,} orders  |  {len(spend)} spend rows")


# ─────────────────────────────────────────────────────────────
#  2. FUNNEL ANALYSIS
# ─────────────────────────────────────────────────────────────

funnel = sessions.groupby("channel").agg(
    sessions=("session_id", "count")
).reset_index()

purchases_by_ch = orders.groupby("channel").agg(
    purchases=("order_id", "count"),
    revenue=("revenue", "sum")
).reset_index()

funnel = funnel.merge(purchases_by_ch, on="channel", how="left").fillna(0)
funnel["atc_sessions"]      = (funnel["sessions"] * np.random.uniform(0.18, 0.26, len(funnel))).astype(int)
funnel["checkout_sessions"] = (funnel["atc_sessions"] * np.random.uniform(0.45, 0.65, len(funnel))).astype(int)
funnel["cvr_pct"]           = (funnel["purchases"] / funnel["sessions"] * 100).round(2)
funnel["atc_rate_pct"]      = (funnel["atc_sessions"] / funnel["sessions"] * 100).round(1)
funnel["checkout_rate_pct"] = (funnel["checkout_sessions"] / funnel["atc_sessions"] * 100).round(1)

print("\n── FUNNEL ANALYSIS ──────────────────────────────────────")
print(funnel[["channel","sessions","atc_sessions","checkout_sessions","purchases","cvr_pct"]].to_string(index=False))


# ─────────────────────────────────────────────────────────────
#  3. ATTRIBUTION MODELS
# ─────────────────────────────────────────────────────────────

def first_touch(orders_df):
    """Credit 100% of revenue to the first channel a user was seen on."""
    first = (orders_df.sort_values("order_date")
                      .groupby("user_id")
                      .first()
                      .reset_index()[["user_id","channel"]]
                      .rename(columns={"channel":"first_channel"}))
    merged = orders_df.merge(first, on="user_id")
    return (merged.groupby("first_channel")
                  .agg(orders=("order_id","count"), revenue=("revenue","sum"))
                  .reset_index()
                  .rename(columns={"first_channel":"channel"})
                  .sort_values("revenue", ascending=False))


def last_touch(orders_df):
    """Credit 100% of revenue to the most recent channel."""
    return (orders_df.groupby("channel")
                     .agg(orders=("order_id","count"), revenue=("revenue","sum"))
                     .reset_index()
                     .sort_values("revenue", ascending=False))


def linear_attribution(orders_df, sessions_df):
    """Split revenue equally across every channel touchpoint per user."""
    user_channels = sessions_df.groupby("user_id")["channel"].apply(list).reset_index()
    user_orders   = orders_df.groupby("user_id")["revenue"].sum().reset_index()
    merged = user_orders.merge(user_channels, on="user_id")
    rows = []
    for _, row in merged.iterrows():
        unique_channels = list(dict.fromkeys(row["channel"]))  # preserve order, deduplicate
        share = row["revenue"] / len(unique_channels)
        for ch in unique_channels:
            rows.append({"channel": ch, "revenue_attributed": share})
    result = (pd.DataFrame(rows)
               .groupby("channel")["revenue_attributed"]
               .sum()
               .reset_index()
               .sort_values("revenue_attributed", ascending=False))
    return result


ft  = first_touch(orders)
lt  = last_touch(orders)
lin = linear_attribution(orders, sessions)

print("\n── ATTRIBUTION COMPARISON (Revenue ₹) ──────────────────")
compare = ft[["channel","revenue"]].rename(columns={"revenue":"first_touch_rev"})
compare = compare.merge(lt[["channel","revenue"]].rename(columns={"revenue":"last_touch_rev"}), on="channel")
compare = compare.merge(lin.rename(columns={"revenue_attributed":"linear_rev"}), on="channel")
compare[["first_touch_rev","last_touch_rev","linear_rev"]] = \
    compare[["first_touch_rev","last_touch_rev","linear_rev"]].round(0).astype(int)
print(compare.to_string(index=False))


# ─────────────────────────────────────────────────────────────
#  4. ROAS PER CHANNEL PER MONTH
# ─────────────────────────────────────────────────────────────

monthly_revenue = (orders.groupby(["month","channel"])
                          .agg(revenue=("revenue","sum"))
                          .reset_index())

roas_df = monthly_revenue.merge(spend, on=["month","channel"], how="left").fillna(0)
roas_df["roas"] = np.where(
    roas_df["spend_inr"] > 0,
    (roas_df["revenue"] / roas_df["spend_inr"]).round(2),
    np.nan
)

print("\n── ROAS PER CHANNEL ─────────────────────────────────────")
roas_summary = (roas_df.groupby("channel")
                        .apply(lambda x: pd.Series({
                            "total_spend_inr": round(x["spend_inr"].sum()),
                            "total_revenue_inr": round(x["revenue"].sum()),
                            "avg_roas": round(x.loc[x["spend_inr"]>0,"roas"].mean(), 2)
                        }))
                        .reset_index()
                        .sort_values("avg_roas", ascending=False))
print(roas_summary.to_string(index=False))


# ─────────────────────────────────────────────────────────────
#  5. COHORT LTV BY ACQUISITION CHANNEL
# ─────────────────────────────────────────────────────────────

ltv_data = pd.DataFrame([
    {"channel": ch, "cohort_size": int(len(orders[orders.channel==ch]["user_id"].unique())),
     "ltv_90d": cfg["ltv_90d"],
     "ltv_180d": round(cfg["ltv_90d"] * np.random.uniform(1.4, 1.7), 0),
     "aov": round(orders[orders.channel==ch]["revenue"].mean(), 0) if ch in orders.channel.values else 0}
    for ch, cfg in CHANNELS.items()
])

print("\n── COHORT LTV ───────────────────────────────────────────")
print(ltv_data.to_string(index=False))


# ─────────────────────────────────────────────────────────────
#  6. HEADLINE INSIGHT — BUDGET REALLOCATION SCENARIO
# ─────────────────────────────────────────────────────────────

google_monthly_spend     = CHANNELS["google_ads"]["monthly_spend"]
influencer_monthly_spend = CHANNELS["influencer"]["monthly_spend"]
shift_amount             = google_monthly_spend * 0.20  # shift 20% of Google budget

google_ltv     = CHANNELS["google_ads"]["ltv_90d"]
influencer_ltv = CHANNELS["influencer"]["ltv_90d"]

# Additional customers from the shifted budget (rough estimate)
google_cac     = google_monthly_spend / max(len(orders[orders.channel=="google_ads"]) / MONTHS, 1)
influencer_cac = influencer_monthly_spend / max(len(orders[orders.channel=="influencer"]) / MONTHS, 1)

extra_customers_per_month = shift_amount / influencer_cac
lost_customers_per_month  = shift_amount / google_cac

incremental_ltv_per_month = (
    extra_customers_per_month * influencer_ltv
    - lost_customers_per_month * google_ltv
)
incremental_ltv_6m = incremental_ltv_per_month * MONTHS

print("\n── BUDGET REALLOCATION SCENARIO ─────────────────────────")
print(f"  Shift ₹{shift_amount:,.0f}/month from Google Ads to Influencer")
print(f"  Extra influencer customers/month:  {extra_customers_per_month:.1f}")
print(f"  Lost Google customers/month:       {lost_customers_per_month:.1f}")
print(f"  Net incremental LTV/month:         ₹{incremental_ltv_per_month:,.0f}")
print(f"  6-month projected incremental rev: ₹{incremental_ltv_6m:,.0f}")
print(f"\n  KEY INSIGHT: Influencer LTV ₹{influencer_ltv:,} vs Google Ads ₹{google_ltv:,}")
print(f"  Shifting 20% of Google budget → ~₹{incremental_ltv_6m/100000:.1f}L additional revenue over 6 months")


# ─────────────────────────────────────────────────────────────
#  7. VISUALIZATIONS
# ─────────────────────────────────────────────────────────────

PALETTE = {
    "google_ads": "#4285F4",
    "instagram":  "#E1306C",
    "influencer": "#FF7043",
    "organic":    "#34A853",
    "direct":     "#9E9E9E",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor("#0F1117")
for ax in axes.flatten():
    ax.set_facecolor("#1A1D2E")
    ax.tick_params(colors="#B0B3C1")
    ax.spines["bottom"].set_color("#2A2D3E")
    ax.spines["left"].set_color("#2A2D3E")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.title.set_color("#E8EAF6")
    ax.xaxis.label.set_color("#B0B3C1")
    ax.yaxis.label.set_color("#B0B3C1")

# Plot 1 — Funnel drop-off
ax1 = axes[0, 0]
stages = ["Sessions", "Add to Cart", "Checkout", "Purchase"]
funnel_sorted = funnel.sort_values("sessions", ascending=False).head(4)
x = np.arange(len(stages))
width = 0.15
for i, (_, row) in enumerate(funnel_sorted.iterrows()):
    vals = [row["sessions"], row["atc_sessions"], row["checkout_sessions"], row["purchases"]]
    bars = ax1.bar(x + i * width, vals, width, label=row["channel"],
                   color=PALETTE[row["channel"]], alpha=0.85)
ax1.set_title("Conversion Funnel by Channel", fontweight="bold", pad=10)
ax1.set_xticks(x + width * 1.5)
ax1.set_xticklabels(stages)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}K" if v >= 1000 else str(int(v))))
ax1.legend(fontsize=8, labelcolor="#B0B3C1", facecolor="#1A1D2E", edgecolor="#2A2D3E")

# Plot 2 — LTV by Channel
ax2 = axes[0, 1]
ltv_sorted = ltv_data.sort_values("ltv_90d", ascending=True)
colors = [PALETTE[c] for c in ltv_sorted["channel"]]
bars = ax2.barh(ltv_sorted["channel"], ltv_sorted["ltv_90d"], color=colors, alpha=0.85)
ax2.bar_label(bars, labels=[f"₹{v:,.0f}" for v in ltv_sorted["ltv_90d"]],
              color="#E8EAF6", padding=6, fontsize=9)
ax2.set_title("90-Day LTV by Acquisition Channel", fontweight="bold", pad=10)
ax2.set_xlabel("LTV (₹)")
ax2.axvline(ltv_sorted["ltv_90d"].mean(), color="#FFD700", linestyle="--", linewidth=1, alpha=0.7)
ax2.text(ltv_sorted["ltv_90d"].mean() + 30, 0.2, "avg", color="#FFD700", fontsize=8)

# Plot 3 — Attribution comparison
ax3 = axes[1, 0]
x2 = np.arange(len(compare))
w = 0.28
ax3.bar(x2 - w, compare["first_touch_rev"] / 1000, w, label="First Touch", color="#5C6BC0", alpha=0.85)
ax3.bar(x2,     compare["last_touch_rev"]  / 1000, w, label="Last Touch",  color="#26A69A", alpha=0.85)
ax3.bar(x2 + w, compare["linear_rev"]     / 1000, w, label="Linear",       color="#EF5350", alpha=0.85)
ax3.set_xticks(x2)
ax3.set_xticklabels(compare["channel"], rotation=12, ha="right", fontsize=9)
ax3.set_title("Attribution Model Comparison", fontweight="bold", pad=10)
ax3.set_ylabel("Revenue (₹K)")
ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"₹{v:.0f}K"))
ax3.legend(fontsize=8, labelcolor="#B0B3C1", facecolor="#1A1D2E", edgecolor="#2A2D3E")

# Plot 4 — ROAS over time (paid channels only)
ax4 = axes[1, 1]
paid_channels = ["google_ads", "instagram", "influencer"]
roas_pivot = (roas_df[roas_df.channel.isin(paid_channels)]
              .pivot_table(index="month", columns="channel", values="roas", aggfunc="mean"))
for ch in paid_channels:
    if ch in roas_pivot.columns:
        ax4.plot(roas_pivot.index, roas_pivot[ch], marker="o", linewidth=2,
                 markersize=5, color=PALETTE[ch], label=ch)
ax4.set_title("ROAS Trend — Paid Channels", fontweight="bold", pad=10)
ax4.set_xlabel("Month")
ax4.set_ylabel("ROAS (× return)")
ax4.axhline(1, color="#FF5252", linestyle="--", linewidth=1, alpha=0.6)
ax4.text(0, 1.05, "breakeven", color="#FF5252", fontsize=8, transform=ax4.get_yaxis_transform())
ax4.legend(fontsize=8, labelcolor="#B0B3C1", facecolor="#1A1D2E", edgecolor="#2A2D3E")
plt.xticks(rotation=30, ha="right")

os.makedirs("outputs", exist_ok=True)

plt.tight_layout(pad=2.5)
plt.savefig("outputs/attribution_analysis.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print("\nSaved: attribution_analysis.png")


# ─────────────────────────────────────────────────────────────
#  8. EXPORT POWER BI–READY CSVs
# ─────────────────────────────────────────────────────────────

# Prepare clean exports



funnel_export = funnel[["channel","sessions","atc_sessions","checkout_sessions","purchases",
                         "revenue","cvr_pct","atc_rate_pct"]].copy()
funnel_export.columns = ["Channel","Sessions","Add_to_Cart","Checkout","Purchases",
                          "Revenue_INR","CVR_Pct","ATC_Rate_Pct"]

attribution_export = compare.copy()
attribution_export.columns = ["Channel","FirstTouch_Rev","LastTouch_Rev","Linear_Rev"]

roas_export = roas_df[roas_df["spend_inr"] > 0].copy()
roas_export.columns = ["Month","Channel","Revenue_INR","Spend_INR","ROAS"]

ltv_export = ltv_data.copy()
ltv_export.columns = ["Channel","Cohort_Size","LTV_90d_INR","LTV_180d_INR","AOV_INR"]

funnel_export.to_csv("outputs/powerbi_funnel.csv", index=False)
attribution_export.to_csv("outputs/powerbi_attribution.csv", index=False)
roas_export.to_csv("outputs/powerbi_roas.csv", index=False)
ltv_export.to_csv("outputs/powerbi_ltv.csv", index=False)

print("\nPower BI CSVs exported:")
print("  powerbi_funnel.csv")
print("  powerbi_attribution.csv")
print("  powerbi_roas.csv")
print("  powerbi_ltv.csv")
print("\nDone! ✓")
