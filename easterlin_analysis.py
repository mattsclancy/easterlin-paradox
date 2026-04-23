import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy import stats
import statsmodels.formula.api as smf
from pathlib import Path

BASE = Path(__file__).parent   # repo root
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Load ───────────────────────────────────────────────────────────────────────
gdp = pd.read_csv(BASE / "data/gdp-per-capita-worldbank/gdp-per-capita-worldbank.csv")
happy = pd.read_csv(BASE / "data/happiness-cantril-ladder/happiness-cantril-ladder.csv")

gdp = gdp.rename(columns={
    "GDP per capita": "gdp",
    "World region according to OWID": "region",
})
happy = happy.rename(columns={"Self-reported life satisfaction": "happiness"})

# Drop aggregate rows (OWID_ codes like OWID_AFR)
gdp = gdp[gdp["Code"].notna() & ~gdp["Code"].str.startswith("OWID")]
happy = happy[happy["Code"].notna() & ~happy["Code"].str.startswith("OWID")]

df_full = pd.merge(
    gdp[["Entity", "Code", "Year", "gdp", "region"]],
    happy[["Entity", "Code", "Year", "happiness"]],
    on=["Entity", "Code", "Year"],
).dropna(subset=["gdp", "happiness"])
df_full["log_gdp"] = np.log(df_full["gdp"])

df_pre = df_full[df_full["Year"] <= 2019].copy()

for label, df in [("full", df_full), ("2011-2019", df_pre)]:
    print(f"\n[{label}] n={len(df)}, countries={df['Entity'].nunique()}, years={df['Year'].min()}–{df['Year'].max()}")

# Region color palette
REGION_COLORS = {
    "Africa":         "#d7191c",
    "Asia":           "#e08214",
    "Europe":         "#2c7bb6",
    "North America":  "#1a9641",
    "South America":  "#7b3294",
    "Oceania":        "#a6611a",
}
def region_color(region):
    return REGION_COLORS.get(region, "#888888")


# ── Chart functions ────────────────────────────────────────────────────────────
def chart_scatter(df, fname, title):
    fig, ax = plt.subplots(figsize=(11, 6))

    for region, grp in df.groupby("region"):
        ax.scatter(
            grp["log_gdp"], grp["happiness"],
            color=region_color(region), alpha=0.25, s=14, label=region, rasterized=True,
        )

    slope, intercept, r, _, _ = stats.linregress(df["log_gdp"], df["happiness"])
    x_all = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
    ax.plot(x_all, intercept + slope * x_all, color="black", lw=2.2,
            label=f"OLS  β = {slope:.2f},  R² = {r**2:.2f}")

    ax.set_xlabel("Log GDP per capita (2021 int'l $, PPP)", fontsize=12)
    ax.set_ylabel("Self-reported life satisfaction (0–10)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=9.5, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUTPUT / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}  (β={slope:.3f}, R²={r**2:.3f})")
    return slope, intercept


def chart_trendlines(df, pooled_slope, pooled_intercept, fname, title, MIN_OBS=6):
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
    print(f"  Countries with ≥{MIN_OBS} obs: {len(cr)}")
    print(f"  Median slope: {cr['slope'].median():.3f}, "
          f"% positive: {(cr['slope'] > 0).mean()*100:.1f}%")
    for region, rg in cr.groupby("region"):
        print(f"    {region}: median={rg['slope'].median():.3f}, n={len(rg)}")

    fig, ax = plt.subplots(figsize=(11, 6))

    slope_vals = cr["slope"].values
    vmax = np.percentile(np.abs(slope_vals), 95)
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)
    cmap = plt.cm.RdBu

    for _, row in cr.iterrows():
        color = cmap(norm(row["slope"]))
        x = np.linspace(row["log_gdp_min"], row["log_gdp_max"], 50)
        y = row["intercept"] + row["slope"] * x
        ax.plot(x, y, color=color, alpha=0.6, lw=1.3)

    x_all = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
    ax.plot(x_all, pooled_intercept + pooled_slope * x_all, color="black", lw=2.2, ls="--",
            label=f"Pooled OLS  β = {pooled_slope:.2f}")

    sm_scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm_scalar.set_array([])
    cbar = fig.colorbar(sm_scalar, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label("Within-country slope (β)", fontsize=11)

    ax.set_xlabel("Log GDP per capita (2021 int'l $, PPP)", fontsize=12)
    ax.set_ylabel("Self-reported life satisfaction (0–10)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=9.5, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUTPUT / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


# ── Run both samples ───────────────────────────────────────────────────────────
print("\n── Full sample (2011–2024) ──")
slope_p, intercept_p = chart_scatter(
    df_full,
    "01_scatter_pooled.png",
    "Income and Life Satisfaction: Cross-Country Evidence",
)
chart_trendlines(
    df_full, slope_p, intercept_p,
    "02_country_trendlines.png",
    "Within-Country Trends: Income and Life Satisfaction by Country",
)

print("\n── Pre-COVID robustness (2011–2019) ──")
slope_pre, intercept_pre = chart_scatter(
    df_pre,
    "01_scatter_pooled_2011_2019.png",
    "Income and Life Satisfaction: Cross-Country Evidence (2011–2019)",
)
chart_trendlines(
    df_pre, slope_pre, intercept_pre,
    "02_country_trendlines_2011_2019.png",
    "Within-Country Trends: Income and Life Satisfaction by Country (2011–2019)",
)


# ── Chart 3: Two-way FE (Frisch–Waugh residuals) — full sample ────────────────
def chart_twfe(df, fname, title):
    df2 = df.copy()

    country_gdp_mean = df2.groupby("Entity")["log_gdp"].transform("mean")
    year_gdp_mean    = df2.groupby("Year")["log_gdp"].transform("mean")
    grand_gdp_mean   = df2["log_gdp"].mean()

    country_hap_mean = df2.groupby("Entity")["happiness"].transform("mean")
    year_hap_mean    = df2.groupby("Year")["happiness"].transform("mean")
    grand_hap_mean   = df2["happiness"].mean()

    df2["resid_gdp"]   = df2["log_gdp"]   - country_gdp_mean - year_gdp_mean  + grand_gdp_mean
    df2["resid_happy"] = df2["happiness"] - country_hap_mean - year_hap_mean + grand_hap_mean

    twfe = smf.ols("happiness ~ log_gdp + C(Entity) + C(Year)", data=df2).fit(cov_type="HC1")
    beta_twfe = twfe.params["log_gdp"]
    se_twfe   = twfe.bse["log_gdp"]
    print(f"  TWFE: β = {beta_twfe:.3f}  (HC1 SE = {se_twfe:.3f})")

    fw_slope, fw_intercept, _, _, _ = stats.linregress(df2["resid_gdp"], df2["resid_happy"])
    x_res = np.linspace(df2["resid_gdp"].quantile(0.005), df2["resid_gdp"].quantile(0.995), 200)

    fig, ax = plt.subplots(figsize=(11, 6))

    for region, grp in df2.groupby("region"):
        ax.scatter(
            grp["resid_gdp"], grp["resid_happy"],
            color=region_color(region), alpha=0.25, s=14, label=region, rasterized=True,
        )

    ax.plot(x_res, fw_intercept + fw_slope * x_res, color="black", lw=2.2,
            label=f"TWFE  β = {beta_twfe:.2f}  (SE = {se_twfe:.2f})")
    ax.axhline(0, color="gray", lw=0.7)
    ax.axvline(0, color="gray", lw=0.7)

    ax.set_xlabel("Log GDP per capita (residual after country & year FE)", fontsize=12)
    ax.set_ylabel("Life satisfaction (residual after country & year FE)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=9.5, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUTPUT / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")

print("\n── TWFE ──")
chart_twfe(df_full, "03_twfe_residuals.png",
           "Two-Way Fixed Effects: Within-Country, Within-Year Variation")
