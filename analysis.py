"""
analysis.py
-----------
Hypothesis testing for equity in NSW early childhood education.

Three questions, three classical tests, each with an effect size:

  1. ANOVA       Does the 600-hour attendance rate differ across the five
                 SEIFA socio-economic quintiles?      -> F-test, eta-squared, Tukey HSD
  2. Chi-square  Is service quality rating associated with SEIFA quintile?
                                                       -> chi-square, Cramer's V
  3. t-test      Does 600-hour attendance differ between Metro and Regional areas?
                                                       -> Welch t-test, Cohen's d

Run order:  python generate_data.py   then   python analysis.py
Each "# %%" marks a notebook cell (Jupyter / VS Code).
"""

# %% [Imports]
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)

# %% [1. Load data]
df = pd.read_csv("data/ecec_equity_data.csv")
print(f"Rows: {len(df)}")
print(df.head())
print("\nGroup sizes by quintile:")
print(df["seifa_quintile"].value_counts().sort_index())

# %% ----------------------------------------------------------------------
# TEST 1 — ANOVA: 600-hour attendance across SEIFA quintiles
# -------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TEST 1 — ONE-WAY ANOVA: attendance across SEIFA quintiles")
print("=" * 70)

groups = [g["attendance_600_rate"].values
          for _, g in df.groupby("seifa_quintile")]
f_stat, p_anova = stats.f_oneway(*groups)

# Effect size: eta-squared = SS_between / SS_total (from the ANOVA table)
model = smf.ols("attendance_600_rate ~ C(seifa_quintile)", data=df).fit()
anova_tbl = sm.stats.anova_lm(model, typ=2)
ss_between = anova_tbl.loc["C(seifa_quintile)", "sum_sq"]
ss_total = anova_tbl["sum_sq"].sum()
eta_sq = ss_between / ss_total

print(f"F = {f_stat:.2f},  p = {p_anova:.3g}")
print(f"eta-squared (effect size) = {eta_sq:.3f}  "
      f"({'large' if eta_sq >= 0.14 else 'medium' if eta_sq >= 0.06 else 'small'} effect)")
print("\nMean attendance by quintile:")
print(df.groupby("seifa_quintile")["attendance_600_rate"].agg(["mean", "std", "count"]).round(2))

# Post-hoc: which quintiles differ from which?
print("\nTukey HSD post-hoc (which pairs of quintiles differ):")
tukey = pairwise_tukeyhsd(df["attendance_600_rate"], df["seifa_quintile"])
print(tukey.summary())

# Plot
fig, ax = plt.subplots(figsize=(8, 5.5))
sns.boxplot(data=df, x="seifa_quintile", y="attendance_600_rate",
            hue="seifa_quintile", palette="Blues", legend=False, ax=ax)
sns.pointplot(data=df, x="seifa_quintile", y="attendance_600_rate",
              color="#c53030", linestyles="--", ax=ax)
ax.axhline(72, color="grey", linestyle=":", label="National benchmark ~72%")
ax.set_xlabel("SEIFA quintile (1 = most disadvantaged)")
ax.set_ylabel("Children reaching 600 hours (%)")
ax.set_title("600-hour attendance rises with socio-economic advantage")
ax.legend()
fig.tight_layout()
fig.savefig("figures/01_anova_attendance_by_quintile.png", dpi=150)
print("Saved figures/01_anova_attendance_by_quintile.png")

# %% ----------------------------------------------------------------------
# TEST 2 — Chi-square: quality rating x SEIFA quintile
# -------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TEST 2 — CHI-SQUARE: service quality rating vs SEIFA quintile")
print("=" * 70)

ct = pd.crosstab(df["seifa_quintile"], df["quality_rating"])
# Order the quality columns logically
ct = ct[["Working Towards NQS", "Meeting NQS", "Exceeding NQS"]]
print("Contingency table (counts):")
print(ct)

chi2, p_chi, dof, expected = stats.chi2_contingency(ct)

# Effect size: Cramer's V
n = ct.values.sum()
k = min(ct.shape) - 1
cramers_v = np.sqrt(chi2 / (n * k))

print(f"\nchi-square = {chi2:.2f},  dof = {dof},  p = {p_chi:.3g}")
print(f"Cramer's V (effect size) = {cramers_v:.3f}  "
      f"({'large' if cramers_v >= 0.5 else 'medium' if cramers_v >= 0.3 else 'small'} effect)")

# Plot: 100% stacked bar of quality mix by quintile
prop = ct.div(ct.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(8, 5.5))
prop.plot(kind="bar", stacked=True, ax=ax,
          color=["#e53e3e", "#3182ce", "#2f855a"])
ax.set_xlabel("SEIFA quintile (1 = most disadvantaged)")
ax.set_ylabel("Share of services")
ax.set_title("Service quality mix by socio-economic quintile")
ax.legend(title="Quality rating", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.xticks(rotation=0)
fig.tight_layout()
fig.savefig("figures/02_chisquare_quality_by_quintile.png", dpi=150)
print("Saved figures/02_chisquare_quality_by_quintile.png")

# %% ----------------------------------------------------------------------
# TEST 3 — t-test: attendance Metro vs Regional
# -------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TEST 3 — WELCH t-TEST: attendance Metro vs Regional")
print("=" * 70)

metro = df.loc[df["region"] == "Metro", "attendance_600_rate"]
regional = df.loc[df["region"] == "Regional", "attendance_600_rate"]

t_stat, p_t = stats.ttest_ind(metro, regional, equal_var=False)  # Welch

# Effect size: Cohen's d (pooled SD)
nm, nr = len(metro), len(regional)
pooled_sd = np.sqrt(((nm - 1) * metro.var() + (nr - 1) * regional.var()) / (nm + nr - 2))
cohens_d = (metro.mean() - regional.mean()) / pooled_sd

print(f"Metro:    mean {metro.mean():.1f}%  (n={nm})")
print(f"Regional: mean {regional.mean():.1f}%  (n={nr})")
print(f"\nt = {t_stat:.2f},  p = {p_t:.3g}")
print(f"Cohen's d (effect size) = {cohens_d:.3f}  "
      f"({'large' if abs(cohens_d) >= 0.8 else 'medium' if abs(cohens_d) >= 0.5 else 'small'} effect)")

fig, ax = plt.subplots(figsize=(7, 5.5))
sns.barplot(data=df, x="region", y="attendance_600_rate",
            hue="region", palette=["#3182ce", "#dd6b20"], legend=False,
            errorbar="sd", ax=ax)
ax.set_ylabel("Children reaching 600 hours (%)")
ax.set_xlabel("")
ax.set_title("600-hour attendance: Metro vs Regional (bars = mean ± SD)")
fig.tight_layout()
fig.savefig("figures/03_ttest_metro_vs_regional.png", dpi=150)
print("Saved figures/03_ttest_metro_vs_regional.png")

# %% [Save a tidy results summary]
results = pd.DataFrame([
    {"test": "ANOVA (attendance ~ quintile)", "statistic": round(f_stat, 2),
     "p_value": f"{p_anova:.3g}", "effect_size": f"eta^2 = {eta_sq:.3f}"},
    {"test": "Chi-square (quality x quintile)", "statistic": round(chi2, 2),
     "p_value": f"{p_chi:.3g}", "effect_size": f"Cramer's V = {cramers_v:.3f}"},
    {"test": "t-test (Metro vs Regional)", "statistic": round(t_stat, 2),
     "p_value": f"{p_t:.3g}", "effect_size": f"Cohen's d = {cohens_d:.3f}"},
])
results.to_csv("figures/results_summary.csv", index=False)
print("\nResults summary:")
print(results.to_string(index=False))

# %% [Plain-language read-out]
print("\n" + "=" * 70)
print("WHAT THIS MEANS FOR DECISION-MAKERS")
print("=" * 70)
print(f"""
1. Socio-economic gap (ANOVA): The share of children reaching the 600-hour
   preschool benchmark differs significantly across SEIFA quintiles
   (p = {p_anova:.3g}, eta-squared = {eta_sq:.2f}). Attendance rises steadily from
   the most disadvantaged quintile to the most advantaged — the equity gap the
   Start Strong loadings are designed to close.

2. Quality gap (Chi-square): Service quality ratings are significantly
   associated with socio-economic quintile (p = {p_chi:.3g}, Cramer's V =
   {cramers_v:.2f}): "Working Towards NQS" services are concentrated in the most
   disadvantaged areas, while "Exceeding" is more common in advantaged areas.

3. Geographic gap (t-test): Regional areas reach the 600-hour benchmark at a
   significantly lower rate than metro areas (p = {p_t:.3g}, Cohen's d =
   {cohens_d:.2f}).

Policy read-out: disadvantage shows up on three fronts at once — participation,
quality, and geography. Targeted investment (equity and remoteness loadings, and
quality support for services in disadvantaged areas) is supported by all three
tests, each of which reports not just statistical significance but the SIZE of
the gap.
""")
print("Analysis complete. Figures saved to ./figures/")
