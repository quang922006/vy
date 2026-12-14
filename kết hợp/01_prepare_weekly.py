import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = DATA / "processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser(description="Chọn tập cửa hàng cho thực nghiệm Visuelle 2.0.")
parser.add_argument(
    "--cluster",
    choices=("pilot", "cluster_01", "cluster_02"),
    default="pilot",
    help="Hậu tố cho các tệp dữ liệu. Mặc định: pilot.",
)
cluster = parser.parse_args().cluster

stores = {
    "pilot": (12, 30),
    "cluster_01": (3, 12, 30, 36),
    "cluster_02": (18, 19, 46, 47),
}[cluster]

sales = pd.read_csv(DATA / "raw" / "sales.csv", dtype={"external_code": "string"})
sales["retail"] = pd.to_numeric(sales["retail"], errors="coerce")
selected = sales.loc[sales["retail"].isin(stores)].copy()
selected["retail"] = selected["retail"].astype(int)

if set(selected["retail"]) != set(stores):
    raise SystemExit(f"Thiếu dữ liệu cửa hàng: {sorted(set(stores) - set(selected['retail']))}.")

selected["release_date"] = pd.to_datetime(
    selected["release_date"], format="%Y-%m-%d", errors="coerce"
)
required = ["external_code", "release_date"]
missing = selected[required].isna().any(axis=1).sum()
print(f"Số dòng thiếu mã hàng hoặc ngày ra mắt: {missing:,}")
selected = selected.dropna(subset=required)

product_store = ["external_code", "retail"]
if selected.duplicated(product_store).any():
    raise SystemExit("Có dòng trùng theo mã hàng và cửa hàng.")

weekly = selected.melt(
    id_vars=["external_code", "retail", "season", "category", "release_date"],
    value_vars=[str(i) for i in range(12)],
    var_name="product_age_week",
    value_name="sales",
)
weekly["product_age_week"] = weekly["product_age_week"].astype(int)

# Quy ước chạy thử: lấy thứ Hai của tuần chứa ngày đại diện.
date = weekly["release_date"] + pd.to_timedelta(
    weekly["product_age_week"] * 7, unit="D"
)
weekly["target_week"] = date - pd.to_timedelta(date.dt.day_of_week, unit="D")

weekly = weekly.sort_values(product_store + ["product_age_week"])
history = weekly.groupby(product_store)["sales"]
for lag in (1, 2, 3):
    weekly[f"lag_{lag}"] = history.shift(lag)

case_keys = ["external_code", "target_week"]
eligible = weekly.dropna(subset=["sales", "lag_1", "lag_2", "lag_3"])
store_count = eligible.groupby(case_keys)["retail"].transform("nunique")
paired = eligible.loc[store_count.eq(len(stores))].sort_values(case_keys + ["retail"])

if paired.empty:
    raise SystemExit("Không có trường hợp sản phẩm–tuần ghép được đủ cửa hàng trong cụm.")

weekly.to_csv(OUTPUT / f"weekly_sales_{cluster}.csv", index=False)
paired.to_csv(OUTPUT / f"paired_weeks_{cluster}.csv", index=False)

print(f"Số dòng trong bảng tuần: {len(weekly):,}")
print(f"Số trường hợp ghép: {len(paired[case_keys].drop_duplicates()):,}")
print(f"Số mã hàng ghép được: {paired['external_code'].nunique():,}")
print(f"Đã lưu hai bảng tuần vào {OUTPUT}")
