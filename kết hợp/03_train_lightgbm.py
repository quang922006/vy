import argparse
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor

OUTPUT = Path(__file__).resolve().parent / "data" / "processed"
read_options = {"dtype": {"external_code": "string"}}

parser = argparse.ArgumentParser(description="Chọn tập cửa hàng cho thực nghiệm Visuelle 2.0.")
parser.add_argument(
    "--cluster",
    choices=("pilot", "cluster_01", "cluster_02"),
    default="pilot",
    help="Hậu tố cho các tệp dữ liệu. Mặc định: pilot.",
)
cluster = parser.parse_args().cluster

train = pd.read_csv(OUTPUT / f"train_{cluster}.csv", **read_options)
test = pd.read_csv(OUTPUT / f"test_m0_{cluster}.csv", **read_options)

categorical = ["retail", "category", "season"]
features = ["lag_1", "lag_2", "lag_3", "product_age_week", *categorical]

x_train = train[features].copy()
x_test = test[features].copy()

for column in categorical:
    x_train[column] = x_train[column].astype("category")
    categories = x_train[column].cat.categories
    known = x_test[column].isin(categories)
    x_test[column] = pd.Categorical(
        x_test[column].where(known),
        categories=categories,
    )

model = LGBMRegressor(
    objective="regression_l1",
    n_estimators=300,
    learning_rate=0.05,
    random_state=42,
    verbosity=-1,
)
model.fit(x_train, train["sales"], categorical_feature=categorical)

test["forecast_m1"] = model.predict(x_test).clip(min=0)
test["absolute_error_m1"] = (test["sales"] - test["forecast_m1"]).abs()

errors = ["absolute_error_m0", "absolute_error_m1"]
mae_m0, mae_m1 = test[errors].mean()

print(f"MAE M0: {mae_m0:.3f}")
print(f"MAE M1: {mae_m1:.3f}")
print(f"Chênh lệch MAE (M0 - M1): {mae_m0 - mae_m1:+.3f}")
print("\nMAE theo cửa hàng:")
print(test.groupby("retail")[errors].mean().round(3).to_string())

output_file = OUTPUT / f"test_m0_m1_{cluster}.csv"
test.to_csv(output_file, index=False)
print(f"\nĐã lưu: {output_file}")
