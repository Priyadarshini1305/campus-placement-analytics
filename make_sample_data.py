"""Generates a synthetic campus placement dataset (placement_sample.csv)."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 400
df = pd.DataFrame({
    "sl_no": np.arange(1, n + 1),
    "gender": rng.choice(["M", "F"], n),
    "ssc_p": rng.normal(67, 10, n).clip(40, 95).round(2),
    "hsc_p": rng.normal(66, 11, n).clip(40, 95).round(2),
    "degree_p": rng.normal(66, 7, n).clip(50, 91).round(2),
    "workex": rng.choice(["Yes", "No"], n, p=[0.35, 0.65]),
    "etest_p": rng.uniform(50, 98, n).round(2),
    "specialisation": rng.choice(["Mkt&Fin", "Mkt&HR"], n),
    "mba_p": rng.normal(62, 6, n).clip(50, 78).round(2),
})
score = (0.08 * (df.ssc_p - 67) + 0.05 * (df.hsc_p - 66) + 0.10 * (df.degree_p - 66)
         + 1.0 * (df.workex == "Yes") + 0.3 * (df.specialisation == "Mkt&Fin") + 0.9)
df["status"] = np.where(rng.random(n) < 1 / (1 + np.exp(-score)), "Placed", "Not Placed")
sal = 200000 + 3000 * (df.degree_p - 60) + 40000 * (df.workex == "Yes") + rng.normal(0, 30000, n)
df["salary"] = np.where(df.status == "Placed", sal.round(-3), np.nan)
df.to_csv("placement_sample.csv", index=False)
print(df.shape, "->", "placement_sample.csv")
