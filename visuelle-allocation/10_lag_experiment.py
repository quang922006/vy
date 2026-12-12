"""Thực nghiệm 1 mở rộng theo độ trễ tồn 0, 1, 2 tuần (RQ2).

Chạy sau file 04. Dựng lại tồn đúng và tồn trễ 1, 2 tuần bằng đúng quy tắc mô
phỏng của file 04 (có kiểm tra khớp), rồi chạy lưới λ × μ cho từng độ trễ và
từng mức cung, kèm bootstrap theo mã hàng cho các chỉ số chính.

Độ trễ 0 nghĩa là tồn ghi nhận đã đúng, nên cập nhật tồn không còn tác dụng:
đây là mốc đối chứng cho phần lợi ích của dự báo.
"""
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="All-NaN slice")

source = Path(__file__).with_name("04_experiment_allocation.py")
spec = spec_from_file_location("experiment_allocation", source)
base = module_from_spec(spec)
spec.loader.exec_module(base)

FOLDER = base.FOLDER
KEYS = base.KEYS
CASE_KEYS = base.CASE_KEYS
LAGS = (0, 1, 2)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MUS = (0.0, 0.25, 0.5, 0.75, 1.0)
SUPPLY_RATIOS = (0.5, 0.75, 1.0)
N_BOOTSTRAP = 5000
SEED = 42
FIELDS = ["sales", "forecast_m0", "lag_1", "lag_2", "lag_3",
          "stock_lag0", "stock_lag1", "stock_lag2"]


def simulate_lagged_stock(weekly):
    """Giống simulate_stock của file 04, nhưng lưu tồn đúng và tồn trễ 1, 2 tuần."""
    snapshots = []
    histories = weekly.sort_values("product_age_week").groupby(KEYS[:2], sort=False)
    for (product, store), history in histories:
        current = base.INITIAL_STOCK
        past = []
        for row in history.itertuples(index=False):
            snapshots.append((
                product, store, row.target_week, current,
                past[-1] if len(past) >= 1 else np.nan,
                past[-2] if len(past) >= 2 else np.nan,
            ))
            if pd.isna(row.sales):
                break
            arrivals = base.ARRIVAL_QUANTITY if row.product_age_week in base.ARRIVAL_WEEKS else 0
            available = current + arrivals
            if not np.isfinite(row.sales) or row.sales < 0 or row.sales % 1 != 0:
                break
            sold = min(available, int(row.sales))
            past.append(current)
            current = available - sold
    return pd.DataFrame(snapshots, columns=KEYS + ["stock_lag0", "stock_lag1", "stock_lag2"])


def load_cases(cluster):
    stores = base.CLUSTERS[cluster]
    weekly = pd.read_csv(FOLDER / f"weekly_sales_{cluster}.csv", dtype=base.DTYPE)
    test = pd.read_csv(FOLDER / f"test_m0_m1_{cluster}.csv", dtype=base.DTYPE)
    lagged = simulate_lagged_stock(weekly)

    # Kiểm tra: tồn đúng và tồn trễ 1 tuần phải trùng bản mô phỏng của file 04.
    reference = base.simulate_stock(weekly)
    check = lagged.merge(reference, on=KEYS, validate="one_to_one")
    fresh_ok = np.array_equal(check["stock_lag0"].to_numpy(float),
                              check["fresh_stock"].to_numpy(float))
    stale_ok = np.allclose(check["stock_lag1"].to_numpy(float),
                           pd.to_numeric(check["stale_stock"]).to_numpy(float),
                           equal_nan=True)
    if len(check) != len(lagged) or len(check) != len(reference) or not (fresh_ok and stale_ok):
        raise RuntimeError("Tồn mô phỏng không khớp file 04.")
    print("Kiểm tra mô phỏng tồn: khớp file 04 (tồn đúng và tồn trễ 1 tuần).")

    test = test.merge(lagged, on=KEYS, how="left", validate="one_to_one")
    observed = test[["sales", "lag_1", "lag_2", "lag_3"]]
    valid = (np.isfinite(observed) & observed.ge(0) & observed.mod(1).eq(0)).all(axis=1)

    def usable_cases(stock_columns):
        frame = test.loc[valid].dropna(subset=stock_columns)
        return frame.loc[frame.groupby(CASE_KEYS)["retail"].transform("nunique").eq(len(stores))]

    kept = usable_cases(["stock_lag0", "stock_lag1", "stock_lag2"])
    with_lag1 = usable_cases(["stock_lag0", "stock_lag1"])
    n_kept = len(kept[CASE_KEYS].drop_duplicates())
    n_lag1 = len(with_lag1[CASE_KEYS].drop_duplicates())
    print(f"Số ca dùng chung cho cả 3 độ trễ: {n_kept:,} (so với {n_lag1:,} ca nếu chỉ cần trễ 1 tuần).")
    if kept.empty:
        raise RuntimeError("Không có ca đủ dữ liệu cho độ trễ 2 tuần.")

    wide = kept.pivot(index=CASE_KEYS, columns="retail")
    arrays = {name: wide[name].loc[:, list(stores)].to_numpy() for name in FIELDS}
    codes = wide.index.get_level_values("external_code").to_numpy()
    return arrays, codes


def shortage_by_product(forecast, stock, q, arrays, codes):
    allocated = base.allocate(forecast, stock, q)
    fresh = arrays["stock_lag0"].astype(int)
    short = np.maximum(arrays["sales"] - fresh - allocated, 0).sum(axis=1)
    return pd.Series(short).groupby(codes).sum()


def interval(series):
    lower, upper = np.nanquantile(series[1:], [0.025, 0.975])
    return series[0], lower, upper


def run(cluster="pilot"):
    print(f"Cụm: {cluster}")
    arrays, codes = load_cases(cluster)
    reference = arrays["sales"]
    fresh = arrays["stock_lag0"].astype(float)
    recent_total = ((arrays["lag_1"] + arrays["lag_2"] + arrays["lag_3"]) / 3).sum(axis=1)
    n_products = len(set(codes))
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n_products, np.full(n_products, 1 / n_products), size=N_BOOTSTRAP)

    last_l, last_m = len(LAMBDAS) - 1, len(MUS) - 1
    small = 1  # chỉ số của liều 0,25
    rows, grid_rows = [], []
    for supply in SUPPLY_RATIOS:
        q = np.array([ceil(supply * value) for value in recent_total], dtype=int)
        for lag in LAGS:
            stale = arrays[f"stock_lag{lag}"].astype(float)
            columns = []
            for lam in LAMBDAS:
                forecast = (1 - lam) * arrays["forecast_m0"] + lam * reference
                for mu in MUS:
                    stock = (1 - mu) * stale + mu * fresh
                    columns.append(shortage_by_product(forecast, stock, q, arrays, codes).to_numpy())
            values = np.column_stack(columns)
            totals = np.vstack([values.sum(axis=0), weights @ values]).reshape(
                -1, len(LAMBDAS), len(MUS))
            gain = totals[:, :1, :1] - totals
            interaction = gain[:, last_l, last_m] - gain[:, last_l, 0] - gain[:, 0, last_m]

            equivalent = np.full(len(gain), np.nan)
            for b in range(len(gain)):
                curve = np.maximum.accumulate(gain[b, :, 0])
                target = gain[b, 0, last_m]
                if curve[-1] > 0 and 0 < target <= curve[-1]:
                    equivalent[b] = np.interp(target, curve, LAMBDAS)

            metrics = {
                "stock_only_gain": gain[:, 0, last_m],
                "forecast_only_gain": gain[:, last_l, 0],
                "forecast_minus_stock_dose_1": gain[:, last_l, 0] - gain[:, 0, last_m],
                "forecast_minus_stock_dose_0.25": gain[:, small, 0] - gain[:, 0, small],
                "interaction_both_full": interaction,
                "lambda_equivalent_to_full_stock_update": equivalent,
            }
            for name, series in metrics.items():
                estimate, lower, upper = interval(series)
                rows.append({"supply": supply, "lag_weeks": lag, "metric": name,
                             "estimate": estimate, "ci_95_lower": lower, "ci_95_upper": upper})
            for i, lam in enumerate(LAMBDAS):
                for j, mu in enumerate(MUS):
                    grid_rows.append({"supply": supply, "lag_weeks": lag, "lam": lam, "mu": mu,
                                      "shortage": totals[0, i, j]})

    summary = pd.DataFrame(rows)
    summary.to_csv(FOLDER / f"experiment_1_lag_bootstrap_{cluster}.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(FOLDER / f"experiment_1_lag_grid_summary_{cluster}.csv", index=False)

    def text(row):
        if pd.isna(row["estimate"]):
            return "không xác định"
        if row["metric"].startswith("lambda"):
            return f'{row["estimate"]:.2f} [{row["ci_95_lower"]:.2f}, {row["ci_95_upper"]:.2f}]'
        return f'{row["estimate"]:.0f} [{row["ci_95_lower"]:.0f}, {row["ci_95_upper"]:.0f}]'

    summary["text"] = summary.apply(text, axis=1)
    for supply in SUPPLY_RATIOS:
        part = summary.loc[summary["supply"].eq(supply)]
        table = part.pivot(index="lag_weeks", columns="metric", values="text")
        order = ["stock_only_gain", "forecast_only_gain", "forecast_minus_stock_dose_1",
                 "forecast_minus_stock_dose_0.25", "interaction_both_full",
                 "lambda_equivalent_to_full_stock_update"]
        print(f"\nCung {supply:.0%}: ước lượng [khoảng tin cậy 95%], đơn vị thiếu giảm")
        print(table[order].to_string())
        dose = part.loc[part["metric"].eq("forecast_minus_stock_dose_0.25")].set_index("lag_weeks")
        for lag, row in dose.iterrows():
            if row["ci_95_lower"] > 0:
                verdict = "dự báo hơn tồn"
            elif row["ci_95_upper"] < 0:
                verdict = "tồn hơn dự báo"
            else:
                verdict = "chưa phân biệt được"
            print(f"  Liều 0,25, trễ {lag} tuần: {verdict}")
    print(f"\nĐã lưu experiment_1_lag_bootstrap_{cluster}.csv và experiment_1_lag_grid_summary_{cluster}.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", choices=base.CLUSTERS, default="pilot")
    run(parser.parse_args().cluster)
