"""
generate_data.py
-----------------
Builds the analysis dataset for the project
"Equity in NSW Early Childhood Education: Hypothesis Testing across
Socio-Economic Groups".

IMPORTANT — DATA HONESTY NOTE
-----------------------------
This script produces a *simulated* dataset of NSW early childhood communities /
services, calibrated to the real published patterns from:
  - ABS Preschool Attendance 2025: ~72% of children reach 600 hours overall,
    but only ~63% in the most disadvantaged SEIFA quintile (quintile 1).
  - ACECQA NQS data: most services Meet/Exceed the National Quality Standard,
    with "Exceeding" more common in advantaged areas.
  - ABS Preschool Education: metro vs regional participation differences.

It exists so the notebook runs end-to-end immediately and the *hypothesis-testing
method* can be demonstrated. The numbers are illustrative and are NOT official
statistics. To run the identical analysis on the REAL published data, see the
"Using the real data" section of README.md.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(2024)
N = 300                                  # communities / services

# --- SEIFA quintile (1 = most disadvantaged ... 5 = most advantaged) ---------
quintile = RNG.integers(1, 6, size=N)

# --- Metro vs Regional -------------------------------------------------------
# Regional areas skew slightly more disadvantaged.
p_regional = np.clip(0.55 - 0.06 * (quintile - 3), 0.2, 0.85)
region = np.where(RNG.random(N) < p_regional, "Regional", "Metro")

# --- Outcome 1: % of children reaching the 600-hour benchmark ----------------
# Rises with advantage: q1 ~63%, q5 ~80%; regional a few points lower.
attendance_600 = (
    58
    + 4.3 * (quintile - 1)               # advantage lifts attendance
    - np.where(region == "Regional", 3.0, 0.0)
    + RNG.normal(0, 4.0, N)
).clip(35, 99)

# --- Outcome 2: ECEC service quality rating (categorical) --------------------
# Probability of "Exceeding" rises with advantage; "Working Towards" higher in q1.
quality = []
for q in quintile:
    p_exceed = 0.10 + 0.06 * (q - 1)     # 0.10 .. 0.34
    p_working = 0.18 - 0.03 * (q - 1)    # 0.18 .. 0.06
    p_meeting = 1 - p_exceed - p_working
    quality.append(RNG.choice(
        ["Working Towards NQS", "Meeting NQS", "Exceeding NQS"],
        p=[p_working, p_meeting, p_exceed],
    ))

df = pd.DataFrame({
    "area_id": [f"NSW_{i:03d}" for i in range(1, N + 1)],
    "seifa_quintile": quintile,
    "region": region,
    "attendance_600_rate": attendance_600.round(1),
    "quality_rating": quality,
})
df.to_csv("data/ecec_equity_data.csv", index=False)

print(f"Wrote data/ecec_equity_data.csv  ({len(df)} rows)")
print(df.head())
print("\nMean 600-hour attendance by SEIFA quintile:")
print(df.groupby("seifa_quintile")["attendance_600_rate"].mean().round(1))
print("\nQuality rating counts by quintile:")
print(pd.crosstab(df["seifa_quintile"], df["quality_rating"]))
