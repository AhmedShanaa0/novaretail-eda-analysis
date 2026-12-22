"""Rerun the corrected NovaRetail analysis from the UCI file.

Usage: python run_analysis.py [data/Online_Retail.csv]
Writes reports/summary.json (the single source for every README figure)
and regenerates the two charts in images/. The dataset is not redistributed.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis import build_summary, clean_transactions

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/Online Retail.xlsx")
df = (
    pd.read_csv(path, encoding="latin1")
    if path.suffix.lower() == ".csv"
    else pd.read_excel(path)
)
summary = build_summary(df)
Path("reports").mkdir(exist_ok=True)
Path("reports/summary.json").write_text(json.dumps(summary, indent=2))

_, sales, _ = clean_transactions(df)
Path("images").mkdir(exist_ok=True)

monthly = summary["monthly_net_product_revenue_gbp"]
plt.figure(figsize=(10, 4.5))
plt.plot(list(monthly), list(monthly.values()), marker="o")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Net product revenue (GBP)")
plt.title("Monthly net product revenue (Dec 2011 is a partial month)")
plt.tight_layout()
plt.savefig("images/monthly_net_revenue.png", dpi=150)
plt.close()

identified = sales[sales["CustomerID"].notna()]
by_customer = (
    identified.groupby("CustomerID")["TotalPrice"].sum().sort_values(ascending=False)
)
cumulative = by_customer.cumsum() / by_customer.sum()
x = [100 * (i + 1) / len(by_customer) for i in range(len(by_customer))]
plt.figure(figsize=(8, 4.5))
plt.plot(x, 100 * cumulative)
plt.xlabel("Identified customers, ranked by net revenue (%)")
plt.ylabel("Share of identified-customer net revenue (%)")
plt.title("Customer revenue concentration (identified customers only)")
plt.tight_layout()
plt.savefig("images/customer_pareto_corrected.png", dpi=150)
plt.close()

print(json.dumps(summary, indent=2))
