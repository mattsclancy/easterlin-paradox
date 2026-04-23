"""
Robustness check: 5 non-overlapping observations per country.

Cantril data:  take the single row for years 2012, 2015, 2018, 2021, 2024.
GDP data:      average log GDP over the matching 3-year window.
    2012 entry  <- mean log GDP(2010, 2011, 2012)
    2015 entry  <- mean log GDP(2013, 2014, 2015)
    2018 entry  <- mean log GDP(2016, 2017, 2018)
    2021 entry  <- mean log GDP(2019, 2020, 2021)
    2024 entry  <- mean log GDP(2022, 2023, 2024)

Note: 2013 is absent from the WHR dataset (no 2013 edition published).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from pathlib import Path

BASE   = Path(__file__).parent.parent   # repo root
OUTPUT = Path(__file__).parent / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Load raw data ──────────────────────────────────────────────────────────────
gdp = pd.read_csv(BASE / "data/gdp-per-capita-worldbank/gdp-per-capita-worldbank.csv")
happy = pd.read_csv(BASE / "data/happiness-cantril-ladder/happiness-cantril-ladder.csv")

gdp   = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
happy = happy.rename(columns={"Self-reported life satisfaction": "happiness"})

gdp   = gdp[gdp["Code"].notna() & ~gdp["Code"].str.startswith("OWID")]
happy = happy[happy["Code"].notna() & ~happy["Code"].str.startswith("OWID")]

# ── Build 5-period dataset ─────────────────────────────────────────────────────
# Each period is identified by its label year (the Cantril year used).
PERIODS = {
    2012: (2010, 2012),
    2015: (2013, 2015),
    2018: (2016, 2018),
    2021: (2019, 2021),
    2024: (2022, 2024),
}

# GDP: for each entity, compute mean log GDP over each 3-year window
gdp["log_gdp"] = np.log(gdp["gdp"])

gdp_periods = []
for label, (y_start, y_end) in PERIODS.items():
    window = gdp[gdp["Year"].between(y_start, y_end)].copy()
    agg = (window
           .groupby(["Entity", "Code", "region"])["log_gdp"]
           .mean()
           .reset_index()
           .rename(columns={"log_gdp": "log_gdp_avg"}))
    agg["period"] = label
    gdp_periods.append(agg)

gdp_panel = pd.concat(gdp_periods, ignore_index=True)

# Cantril: take the row for each label year directly
happy_periods = happy[happy["Year"].isin(PERIODS.keys())].copy()
happy_periods = happy_periods.rename(columns={"Year": "period"})

# Merge
df = pd.merge(
    gdp_panel[["Entity", "Code", "region", "period", "log_gdp_avg"]],
    happy_periods[["Entity", "Code", "period", "happiness"]],
    on=["Entity", "Code", "period"],
).dropna(subset=["log_gdp_avg", "happiness"])
df = df.rename(columns={"log_gdp_avg": "log_gdp"})

print(f"n={len(df)}, countries={df['Entity'].nunique()}, periods={sorted(df['period'].unique())}")
for period, grp in df.groupby("period"):
    print(f"  {period}: {len(grp)} countries")

# ── Shared helpers ─────────────────────────────────────────────────────────────
REGION_COLORS = {
    "Africa":         "#d7191c",
    "Asia":           "#e08214",
    "Europe":         "#2c7bb6",
    "North America":  "#1a9641",
    "South America":  "#7b3294",
    "Oceania":        "#a6611a",
}
def region_color(r):
    return REGION_COLORS.get(r, "#888888")


# ── Chart 1: Pooled cross-sectional scatter + OLS ─────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))

for region, grp in df.groupby("region"):
    ax.scatter(grp["log_gdp"], grp["happiness"],
               color=region_color(region), alpha=0.35, s=18, label=region, rasterized=True)

slope_p, intercept_p, r_p, _, _ = stats.linregress(df["log_gdp"], df["happiness"])
x_all = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
ax.plot(x_all, intercept_p + slope_p * x_all, color="black", lw=2.2,
        label=f"OLS  β = {slope_p:.2f},  R² = {r_p**2:.2f}")

ax.set_xlabel("Mean log GDP per capita over 3-year window (2021 int'l $, PPP)", fontsize=12)
ax.set_ylabel("Self-reported life satisfaction (0–10)", fontsize=12)
ax.set_title("Income and Life Satisfaction: Cross-Country Evidence\n(5 non-overlapping periods: 2010–12, 2013–15, 2016–18, 2019–21, 2022–24)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "01_scatter_pooled.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nChart 1: β={slope_p:.3f}, R²={r_p**2:.3f}")


# ── Chart 2: Country trendlines ────────────────────────────────────────────────
MIN_OBS = 3   # max 5 periods, so accept ≥3

country_results = []
for (entity, code), grp in df.groupby(["Entity", "Code"]):
    if len(grp) < MIN_OBS:
        continue
    s, b, r, p, se = stats.linregress(grp["log_gdp"], grp["happiness"])
    country_results.append({
        "entity": entity, "code": code,
        "slope": s, "intercept": b, "r2": r**2, "n": len(grp),
        "log_gdp_min": grp["log_gdp"].min(),
        "log_gdp_max": grp["log_gdp"].max(),
        "region": grp["region"].iloc[0],
    })

cr = pd.DataFrame(country_results)
print(f"\nChart 2: {len(cr)} countries with ≥{MIN_OBS} periods")
print(f"  Median slope: {cr['slope'].median():.3f}, "
      f"% positive: {(cr['slope'] > 0).mean()*100:.1f}%")
for region, rg in cr.groupby("region"):
    print(f"    {region}: median={rg['slope'].median():.3f}, n={len(rg)}")

fig, ax = plt.subplots(figsize=(11, 6))

vmax = np.percentile(np.abs(cr["slope"].values), 95)
norm = plt.Normalize(vmin=-vmax, vmax=vmax)
cmap = plt.cm.RdBu

for _, row in cr.iterrows():
    color = cmap(norm(row["slope"]))
    x = np.linspace(row["log_gdp_min"], row["log_gdp_max"], 50)
    y = row["intercept"] + row["slope"] * x
    ax.plot(x, y, color=color, alpha=0.6, lw=1.3)

ax.plot(x_all, intercept_p + slope_p * x_all, color="black", lw=2.2, ls="--",
        label=f"Pooled OLS  β = {slope_p:.2f}")

sm_scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm_scalar.set_array([])
cbar = fig.colorbar(sm_scalar, ax=ax, pad=0.02, shrink=0.85)
cbar.set_label("Within-country slope (β)", fontsize=11)

ax.set_xlabel("Mean log GDP per capita over 3-year window (2021 int'l $, PPP)", fontsize=12)
ax.set_ylabel("Self-reported life satisfaction (0–10)", fontsize=12)
ax.set_title("Within-Country Trends: Income and Life Satisfaction by Country\n(5 non-overlapping periods: 2010–12, 2013–15, 2016–18, 2019–21, 2022–24)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "02_country_trendlines.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart 2 saved.")


# ── Chart 3: TWFE with country-clustered SEs ──────────────────────────────────
df2 = df.copy()

country_gdp_mean = df2.groupby("Entity")["log_gdp"].transform("mean")
period_gdp_mean  = df2.groupby("period")["log_gdp"].transform("mean")
grand_gdp_mean   = df2["log_gdp"].mean()

country_hap_mean = df2.groupby("Entity")["happiness"].transform("mean")
period_hap_mean  = df2.groupby("period")["happiness"].transform("mean")
grand_hap_mean   = df2["happiness"].mean()

df2["resid_gdp"]   = df2["log_gdp"]   - country_gdp_mean - period_gdp_mean + grand_gdp_mean
df2["resid_happy"] = df2["happiness"] - country_hap_mean - period_hap_mean + grand_hap_mean

twfe = smf.ols("happiness ~ log_gdp + C(Entity) + C(period)", data=df2).fit(
    cov_type="cluster", cov_kwds={"groups": df2["Entity"]}
)
beta_twfe = twfe.params["log_gdp"]
se_twfe   = twfe.bse["log_gdp"]
print(f"\nChart 3: TWFE β={beta_twfe:.3f}, clustered SE={se_twfe:.3f}")

fw_slope, fw_intercept, _, _, _ = stats.linregress(df2["resid_gdp"], df2["resid_happy"])
x_res = np.linspace(df2["resid_gdp"].quantile(0.005), df2["resid_gdp"].quantile(0.995), 200)

fig, ax = plt.subplots(figsize=(11, 6))

for region, grp in df2.groupby("region"):
    ax.scatter(grp["resid_gdp"], grp["resid_happy"],
               color=region_color(region), alpha=0.35, s=18, label=region, rasterized=True)

ax.plot(x_res, fw_intercept + fw_slope * x_res, color="black", lw=2.2,
        label=f"TWFE  β = {beta_twfe:.2f}  (clustered SE = {se_twfe:.2f})")
ax.axhline(0, color="gray", lw=0.7)
ax.axvline(0, color="gray", lw=0.7)

ax.set_xlabel("Mean log GDP (residual after country & period FE)", fontsize=12)
ax.set_ylabel("Life satisfaction (residual after country & period FE)", fontsize=12)
ax.set_title("Two-Way Fixed Effects: Within-Country, Within-Period Variation\n(5 non-overlapping periods: 2010–12, 2013–15, 2016–18, 2019–21, 2022–24)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "03_twfe_residuals.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart 3 saved.")


# ── USA spotlight charts ───────────────────────────────────────────────────────
USA       = "United States"
USA_COLOR = "#FFD700"    # gold — distinct from all region colors
USA_EC    = "black"      # edge color for scatter markers

df_usa   = df[df["Entity"] == USA].copy()
df_other = df[df["Entity"] != USA].copy()

df2_usa   = df2[df2["Entity"] == USA].copy()
df2_other = df2[df2["Entity"] != USA].copy()

usa_cr  = cr[cr["entity"] == USA].iloc[0]
usa_slope = usa_cr["slope"]
usa_pct   = (cr["slope"] < usa_slope).mean() * 100
print(f"\nUSA within-country slope: {usa_slope:.3f}  ({usa_pct:.0f}th percentile)")


# Chart 1 + USA
fig, ax = plt.subplots(figsize=(11, 6))

for region, grp in df_other.groupby("region"):
    ax.scatter(grp["log_gdp"], grp["happiness"],
               color=region_color(region), alpha=0.25, s=14, label=region, rasterized=True)

ax.plot(x_all, intercept_p + slope_p * x_all, color="black", lw=2.2,
        label=f"OLS  β = {slope_p:.2f},  R² = {r_p**2:.2f}")

ax.scatter(df_usa["log_gdp"], df_usa["happiness"],
           color=USA_COLOR, s=80, zorder=10, edgecolors=USA_EC, linewidths=0.8,
           label="United States")

# Label the most recent USA period
usa_latest = df_usa.sort_values("period").iloc[-1]
ax.annotate("United States",
            xy=(usa_latest["log_gdp"], usa_latest["happiness"]),
            xytext=(-110, 8), textcoords="offset points",
            fontsize=10, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="black", lw=0.8))

ax.set_xlabel("Mean log GDP per capita over 3-year window (2021 int'l $, PPP)", fontsize=12)
ax.set_ylabel("Self-reported life satisfaction (0–10)", fontsize=12)
ax.set_title("Income and Life Satisfaction: Cross-Country Evidence\n(5 non-overlapping periods: 2010–12, 2013–15, 2016–18, 2019–21, 2022–24)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "01_scatter_usa.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart 1+USA saved.")


# Chart 2 + USA
fig, ax = plt.subplots(figsize=(11, 6))

vmax2 = np.percentile(np.abs(cr["slope"].values), 95)
norm2 = plt.Normalize(vmin=-vmax2, vmax=vmax2)

for _, row in cr[cr["entity"] != USA].iterrows():
    color = cmap(norm2(row["slope"]))
    x = np.linspace(row["log_gdp_min"], row["log_gdp_max"], 50)
    ax.plot(x, row["intercept"] + row["slope"] * x, color=color, alpha=0.5, lw=1.3)

ax.plot(x_all, intercept_p + slope_p * x_all, color="black", lw=2.2, ls="--",
        label=f"Pooled OLS  β = {slope_p:.2f}")

# USA trendline on top
x_usa = np.linspace(usa_cr["log_gdp_min"], usa_cr["log_gdp_max"], 50)
y_usa = usa_cr["intercept"] + usa_cr["slope"] * x_usa
ax.plot(x_usa, y_usa, color=USA_COLOR, lw=3.0, zorder=10,
        solid_capstyle="round", path_effects=None,
        label=f"United States  β = {usa_slope:.2f}")
ax.annotate("United States",
            xy=(x_usa[-1], y_usa[-1]),
            xytext=(6, 0), textcoords="offset points",
            fontsize=10, fontweight="bold", va="center")

sm_scalar2 = plt.cm.ScalarMappable(norm=norm2, cmap=cmap)
sm_scalar2.set_array([])
cbar2 = fig.colorbar(sm_scalar2, ax=ax, pad=0.02, shrink=0.85)
cbar2.set_label("Within-country slope (β)", fontsize=11)

ax.set_xlabel("Mean log GDP per capita over 3-year window (2021 int'l $, PPP)", fontsize=12)
ax.set_ylabel("Self-reported life satisfaction (0–10)", fontsize=12)
ax.set_title("Within-Country Trends: Income and Life Satisfaction by Country\n(5 non-overlapping periods: 2010–12, 2013–15, 2016–18, 2019–21, 2022–24)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "02_trendlines_usa.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart 2+USA saved.")


# Chart 3 + USA
fig, ax = plt.subplots(figsize=(11, 6))

for region, grp in df2_other.groupby("region"):
    ax.scatter(grp["resid_gdp"], grp["resid_happy"],
               color=region_color(region), alpha=0.25, s=14, label=region, rasterized=True)

ax.plot(x_res, fw_intercept + fw_slope * x_res, color="black", lw=2.2,
        label=f"TWFE  β = {beta_twfe:.2f}  (clustered SE = {se_twfe:.2f})")
ax.axhline(0, color="gray", lw=0.7)
ax.axvline(0, color="gray", lw=0.7)

ax.scatter(df2_usa["resid_gdp"], df2_usa["resid_happy"],
           color=USA_COLOR, s=80, zorder=10, edgecolors=USA_EC, linewidths=0.8,
           label="United States")

usa2_latest = df2_usa.sort_values("period").iloc[-1]
ax.annotate("United States",
            xy=(usa2_latest["resid_gdp"], usa2_latest["resid_happy"]),
            xytext=(8, 8), textcoords="offset points",
            fontsize=10, fontweight="bold")

ax.set_xlabel("Mean log GDP (residual after country & period FE)", fontsize=12)
ax.set_ylabel("Life satisfaction (residual after country & period FE)", fontsize=12)
ax.set_title("Two-Way Fixed Effects: Within-Country, Within-Period Variation\n(5 non-overlapping periods: 2010–12, 2013–15, 2016–18, 2019–21, 2022–24)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "03_twfe_usa.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart 3+USA saved.")


# Chart 4: KDE of within-country slopes with USA marked
from scipy.stats import gaussian_kde

slopes = cr["slope"].values
kde = gaussian_kde(slopes, bw_method="silverman")
x_kde = np.linspace(slopes.min() - 2, slopes.max() + 2, 500)
y_kde = kde(x_kde)

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(x_kde, y_kde, color="#2c7bb6", lw=2.2)
ax.fill_between(x_kde, y_kde, alpha=0.2, color="#2c7bb6")
ax.axvline(usa_slope, color=USA_COLOR, lw=2.5, zorder=10,
           label=f"United States  β = {usa_slope:.2f}  ({usa_pct:.0f}th percentile)")
ax.axvline(0, color="gray", lw=1.2, ls="--", alpha=0.7, label="β = 0")

ax.set_xlabel("Within-country slope (β)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Distribution of Within-Country Income–Happiness Slopes, 148 Countries",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "04_slope_kde.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart 4 (slope KDE) saved.")
