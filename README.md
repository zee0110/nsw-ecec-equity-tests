# Equity in NSW Early Childhood Education — Hypothesis Testing

A statistical hypothesis-testing project examining whether **preschool
participation, service quality, and geographic access differ across
socio-economic groups** in New South Wales — quantifying not just whether gaps
exist, but **how large** they are.

Built with Python (`scipy`, `statsmodels`) using three classical tests, each
reported with an **effect size** and a plain-language read-out for non-technical
decision-makers.

---

## Questions and tests

| # | Question | Test | Effect size |
|---|---|---|---|
| 1 | Does the 600-hour attendance rate differ across the five SEIFA quintiles? | One-way **ANOVA** (+ Tukey HSD post-hoc) | eta-squared |
| 2 | Is service quality rating associated with SEIFA quintile? | **Chi-square** test of independence | Cramér's V |
| 3 | Does 600-hour attendance differ between Metro and Regional areas? | Welch **t-test** | Cohen's d |

Every test reports the test statistic, the p-value **and** an effect size,
because statistical significance alone does not tell a decision-maker how big a
gap is.

## Key results

- **ANOVA:** 600-hour attendance differs significantly across SEIFA quintiles
  (p < 0.001), with a **large** effect (eta-squared ≈ 0.68). Tukey HSD shows
  every quintile differs from every other — a clean socio-economic gradient,
  rising from the most disadvantaged quintile to the most advantaged.
- **Chi-square:** Service quality rating is significantly associated with SEIFA
  quintile (p < 0.001): "Working Towards NQS" services concentrate in the most
  disadvantaged areas, "Exceeding NQS" in the most advantaged.
- **t-test:** Regional areas reach the 600-hour benchmark at a significantly
  lower rate than metro areas (p < 0.001), a **medium** effect (Cohen's d ≈ 0.7).

### What this means for decision-makers

Disadvantage shows up on three fronts at once — **participation, quality, and
geography**. Each test reports the *size* of the gap, not just its existence.
Targeted investment — the equity and remoteness loadings in the NSW *Start
Strong* funding model, plus quality support for services in disadvantaged areas —
is supported by all three results.

## Figures

| | |
|---|---|
| `figures/01_anova_attendance_by_quintile.png` | Attendance by SEIFA quintile (boxplots + mean trend + benchmark) |
| `figures/02_chisquare_quality_by_quintile.png` | Service quality mix by quintile (100% stacked bar) |
| `figures/03_ttest_metro_vs_regional.png` | Metro vs Regional attendance (mean ± SD) |

`figures/results_summary.csv` holds the statistic, p-value and effect size for all
three tests.

---

## How to run

```bash
pip install -r requirements.txt
python generate_data.py     # builds data/ecec_equity_data.csv
python analysis.py          # runs all three tests, prints results, saves figures
```

Or open **`analysis.ipynb`** in Jupyter / VS Code (outputs already rendered for
viewing on GitHub).

---

## About the data

This repository demonstrates the hypothesis-testing method on a **simulated
dataset** of NSW early childhood communities/services, calibrated to the real
published patterns below. It is built this way so the notebook runs end-to-end
immediately. **The simulated numbers are illustrative and are not official
statistics.**

Calibration references (real, public):

- **ABS Preschool Attendance** — 600-hour benchmark, including the lower rate
  among the most disadvantaged (≈63% vs ≈72% overall):
  <https://www.abs.gov.au/statistics/people/education/preschool-attendance/latest-release>
- **ACECQA NQS data** — service quality ratings (Working Towards / Meeting /
  Exceeding): <https://www.acecqa.gov.au/resources/snapshot-and-reports/nqf-snapshots>
- **ABS Preschool Education** — participation, including metro vs regional:
  <https://www.abs.gov.au/statistics/people/education/preschool-education/latest-release>
- **ABS SEIFA 2021** — the socio-economic quintile classification:
  <https://www.abs.gov.au/statistics/people/people-and-communities/socio-economic-indexes-areas-seifa-australia/latest-release>

### Using the real data

The testing code does **not** change — only the source of
`data/ecec_equity_data.csv`. To run the identical analysis on real data, build a
file with one row per area/service and these columns:
`seifa_quintile` (1–5), `region` (Metro/Regional), `attendance_600_rate`
(from ABS Preschool Attendance), and `quality_rating` (from the ACECQA register).
Assign each area its SEIFA 2021 quintile, save with the same column names, and
re-run `analysis.py`.

---

## Tools

Python · pandas · NumPy · scipy.stats · statsmodels (ANOVA, Tukey HSD) ·
matplotlib · seaborn · Jupyter
