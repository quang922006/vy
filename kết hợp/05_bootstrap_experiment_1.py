import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd

output = Path(__file__).resolve().parent / "data" / ("processed_restock" if os.environ.get("STOCK_SOURCE") == "restock" else "processed")
parser = argparse.ArgumentParser(
    description="Bootstrap ghép cặp theo mã hàng cho Thực nghiệm 1."
)
parser.add_argument(
    "--cluster", choices=("pilot", "cluster_01", "cluster_02"), default="pilot"
)
parser.add_argument("--mode", choices=("multi", "single"), default="multi",
                    help="multi = đa kỳ (chính), single = đơn kỳ (phụ).")
args = parser.parse_args()
cluster = args.cluster
suffix = "" if args.mode == "multi" else "_single"

details = pd.read_csv(
    output / f"experiment_1{suffix}_{cluster}.csv",
    dtype={"external_code": "string"},
)

# Gom tất cả các tuần và cửa hàng của mỗi mã hàng.
by_product = details.pivot_table(
    index="external_code",
    columns=["model", "stock_condition"],
    values="shortage",
    aggfunc="sum",
)

required = [
    ("m0", "fresh_stock"),
    ("m1", "fresh_stock"),
    ("m0", "stale_stock"),
    ("m1", "stale_stock"),
]
by_product = by_product.reindex(columns=required)
if by_product.empty or by_product.isna().any().any():
    raise SystemExit("Dữ liệu rỗng hoặc có mã hàng thiếu một trong bốn phương án.")

benefit_fresh = by_product[("m0", "fresh_stock")] - by_product[("m1", "fresh_stock")]
benefit_stale = by_product[("m0", "stale_stock")] - by_product[("m1", "stale_stock")]

effects = pd.DataFrame({
    "rq1_m1_benefit_fresh": benefit_fresh,
    "m1_benefit_stale": benefit_stale,
    "rq2_fresh_minus_stale": benefit_fresh - benefit_stale,
    "gap_forecast_vs_stock": (
        by_product[("m0", "fresh_stock")] - by_product[("m1", "stale_stock")]
    ),
})

values = effects.to_numpy()
n_products = len(effects)
n_bootstrap = 5000
rng = np.random.default_rng(42)
bootstrap = np.empty((n_bootstrap, values.shape[1]))

for iteration in range(n_bootstrap):
    indices = rng.integers(0, n_products, size=n_products)
    bootstrap[iteration] = values[indices].sum(axis=0)

lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
summary = pd.DataFrame({
    "metric": effects.columns,
    "estimate": values.sum(axis=0),
    "ci_95_lower": lower,
    "ci_95_upper": upper,
})

result_file = output / f"experiment_1{suffix}_bootstrap_{cluster}.csv"
summary.to_csv(result_file, index=False)

print(f"Cụm: {cluster}; chế độ: {args.mode}")
print(f"Số mã hàng: {n_products:,}")
print(f"Số lượt bootstrap: {n_bootstrap:,}")
print(summary.round(2).to_string(index=False))
print(f"\nĐã lưu: {result_file}")
