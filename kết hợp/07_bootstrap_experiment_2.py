import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent / "data" / ("processed_restock" if os.environ.get("STOCK_SOURCE") == "restock" else "processed")
parser = argparse.ArgumentParser(description="Bootstrap ghép cặp cho Thực nghiệm 2.")
parser.add_argument("--mode", choices=("multi", "single"), default="multi",
                    help="multi = đa kỳ (chính), single = đơn kỳ (phụ).")
mode = parser.parse_args().mode
suffix = "" if mode == "multi" else "_single"
details = pd.read_csv(
    folder / f"experiment_2{suffix}_pilot.csv",
    dtype={"external_code": "string"},
)

policies = ["round_robin", "priority"]
paired = details.loc[details["policy"].isin(policies)].pivot(
    index=["scenario", "target_week", "external_code"],
    columns="policy",
    values="shortage",
).reindex(columns=policies)

if paired.empty or paired.isna().any().any():
    raise SystemExit("Thiếu kết quả ghép cặp của luân phiên hoặc ưu tiên.")

difference = paired["round_robin"] - paired["priority"]
by_product = difference.groupby(level=["scenario", "external_code"]).sum()

rng = np.random.default_rng(42)
rows = []
for scenario, group in by_product.groupby(level="scenario"):
    values = group.to_numpy()
    n_products = len(values)
    boot = np.empty(5000)

    for i in range(len(boot)):
        sampled = rng.integers(0, n_products, size=n_products)
        boot[i] = values[sampled].sum()

    lower, upper = np.quantile(boot, [0.025, 0.975])
    rows.append({
        "scenario": scenario,
        "n_products": n_products,
        "round_robin_minus_priority": values.sum(),
        "ci_95_lower": lower,
        "ci_95_upper": upper,
    })

summary = pd.DataFrame(rows)
result_file = folder / f"experiment_2{suffix}_bootstrap_pilot.csv"
summary.to_csv(result_file, index=False)
print(summary.round(2).to_string(index=False))
print(f"\nĐã lưu: {result_file}")