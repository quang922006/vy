import argparse
from pathlib import Path

import pandas as pd

OUTPUT = Path(__file__).resolve().parent / "data" / "processed"

parser = argparse.ArgumentParser(description="Chọn tập cửa hàng cho thực nghiệm Visuelle 2.0.")
parser.add_argument(
    "--cluster",
    choices=("pilot", "cluster_01", "cluster_02"),
    default="pilot",
    help="Hậu tố cho các tệp dữ liệu. Mặc định: pilot.",
)
cluster = parser.parse_args().cluster

data = pd.read_csv(
    OUTPUT / f"paired_weeks_{cluster}.csv",
    dtype={"external_code": "string"},
    parse_dates=["target_week"],
)

# Giữ mốc chia của lượt chạy thử đã thực hiện.
week_end = data["target_week"] + pd.Timedelta(days=6)
test = data.loc[data["target_week"] >= "2019-01-07"].copy()
train = data.loc[
    (week_end < "2019-01-01")
    & ~data["external_code"].isin(test["external_code"])
].copy()

if train.empty or test.empty:
    raise SystemExit("Tập huấn luyện hoặc kiểm tra rỗng. Hãy kiểm tra mốc tuần.")

case_keys = ["external_code", "target_week"]
for name, frame in [("Huấn luyện", train), ("Kiểm tra", test)]:
    cases = frame[case_keys].drop_duplicates()
    first_week = frame["target_week"].min().date()
    last_week = frame["target_week"].max().date()
    print(
        f"{name}: {len(cases):,} trường hợp, "
        f"{frame['external_code'].nunique():,} mã hàng, "
        f"{first_week} đến {last_week}"
    )

test["forecast_m0"] = test[["lag_1", "lag_2", "lag_3"]].mean(axis=1)
test["absolute_error_m0"] = (test["sales"] - test["forecast_m0"]).abs()

train.to_csv(OUTPUT / f"train_{cluster}.csv", index=False)
test.to_csv(OUTPUT / f"test_m0_{cluster}.csv", index=False)

print(f"\nMAE M0 toàn tập kiểm tra: {test['absolute_error_m0'].mean():.3f}")
print("\nMAE M0 theo cửa hàng:")
print(test.groupby("retail")["absolute_error_m0"].mean().round(3).to_string())
print(f"\nĐã lưu train_{cluster}.csv và test_m0_{cluster}.csv vào {OUTPUT}")
