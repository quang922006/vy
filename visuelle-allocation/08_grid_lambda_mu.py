"""Thực nghiệm 1 mở rộng: lưới liều dự báo λ × liều tồn μ × tỷ lệ cung.

Chạy sau file 04. Tái dùng đúng tập ca và quy tắc chia hàng của file 04, nên
các điểm λ = 0 / μ = 0 / μ = 1 phải trùng bảng tổng hợp của file 04.
"""
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

source = Path(__file__).with_name("04_experiment_allocation.py")
spec = spec_from_file_location("experiment_allocation", source)
base = module_from_spec(spec)
spec.loader.exec_module(base)

FOLDER = base.FOLDER
KEYS = base.KEYS
CASE_KEYS = base.CASE_KEYS
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # liều dự báo: 0 = trung bình trượt, 1 = hoàn hảo
MUS = (0.0, 0.25, 0.5, 0.75, 1.0)       # liều tồn: 0 = tồn chậm, 1 = tồn mới
SUPPLY_RATIOS = (0.5, 0.75, 1.0)
FIELDS = ["sales", "fresh_stock", "stale_stock", "forecast_m0", "forecast_m1",
          "lag_1", "lag_2", "lag_3"]


def load_cases(cluster):
    stores = base.CLUSTERS[cluster]
    """Dựng lại đúng tập ca được chấm của file 04 (cùng bộ lọc)."""
    weekly = pd.read_csv(FOLDER / f"weekly_sales_{cluster}.csv", dtype=base.DTYPE)
    test = pd.read_csv(FOLDER / f"test_m0_m1_{cluster}.csv", dtype=base.DTYPE)
    test = test.merge(base.simulate_stock(weekly), on=KEYS, how="left", validate="one_to_one")
    observed = test[["sales", "lag_1", "lag_2", "lag_3"]]
    valid = (np.isfinite(observed) & observed.ge(0) & observed.mod(1).eq(0)).all(axis=1)
    usable = test.loc[valid].dropna(subset=[
        "fresh_stock", "stale_stock", "known_arrivals", "reported_sales"
    ])
    usable = usable.loc[usable.groupby(CASE_KEYS)["retail"].transform("nunique").eq(len(stores))]
    if usable.empty:
        raise RuntimeError("Không có ca đủ dữ liệu ở tất cả cửa hàng trong cụm.")
    wide = usable.pivot(index=CASE_KEYS, columns="retail")
    arrays = {name: wide[name].loc[:, list(stores)].to_numpy() for name in FIELDS}
    codes = wide.index.get_level_values("external_code").to_numpy()
    return arrays, codes


def shortage_by_product(forecast, stock, q, arrays, codes):
    """Phân bổ rồi chấm thiếu hàng bằng tồn đúng, gộp theo mã hàng."""
    allocated = base.allocate(forecast, stock, q)
    fresh = arrays["fresh_stock"].astype(int)
    short = np.maximum(arrays["sales"] - fresh - allocated, 0).sum(axis=1)
    return pd.Series(short).groupby(codes).sum().rename_axis("external_code")


def run(cluster="pilot"):
    print(f"Cụm: {cluster}")
    arrays, codes = load_cases(cluster)
    reference = arrays["sales"]
    fresh = arrays["fresh_stock"].astype(float)
    stale = arrays["stale_stock"].astype(float)
    recent_total = ((arrays["lag_1"] + arrays["lag_2"] + arrays["lag_3"]) / 3).sum(axis=1)

    pieces = []
    for supply in SUPPLY_RATIOS:
        q = np.array([ceil(supply * value) for value in recent_total], dtype=int)
        for mu in MUS:
            stock = (1 - mu) * stale + mu * fresh
            for lam in LAMBDAS:
                forecast = (1 - lam) * arrays["forecast_m0"] + lam * reference
                result = shortage_by_product(forecast, stock, q, arrays, codes)
                pieces.append(result.rename("shortage").reset_index().assign(
                    supply=supply, forecast_source="blend", lam=lam, mu=mu))
            # Điểm thực tế: LightGBM (M1), đánh dấu lên lưới.
            if mu in (0.0, 1.0):
                result = shortage_by_product(arrays["forecast_m1"], stock, q, arrays, codes)
                pieces.append(result.rename("shortage").reset_index().assign(
                    supply=supply, forecast_source="m1", lam=np.nan, mu=mu))

    details = pd.concat(pieces, ignore_index=True)

    group = ["supply", "forecast_source", "lam", "mu"]
    summary = details.groupby(group, dropna=False)["shortage"].sum().reset_index()
    baseline = summary.loc[
        summary["forecast_source"].eq("blend") & summary["lam"].eq(0) & summary["mu"].eq(0),
        ["supply", "shortage"],
    ].rename(columns={"shortage": "baseline"})
    summary = summary.merge(baseline, on="supply")
    summary["reduction_vs_baseline"] = summary["baseline"] - summary["shortage"]
    summary = summary.drop(columns="baseline")

    # Đối chiếu với bảng tổng hợp của file 04 (cùng tỷ lệ cung).
    reference_table = pd.read_csv(FOLDER / f"experiment_1_summary_{cluster}.csv")
    reference_table = reference_table.set_index(["model", "stock_condition"])["shortage"]
    at_base = summary.loc[summary["supply"].eq(base.SUPPLY_RATIO)]

    def lookup(source_name, lam, mu):
        mask = at_base["forecast_source"].eq(source_name) & at_base["mu"].eq(mu)
        mask &= at_base["lam"].isna() if source_name == "m1" else at_base["lam"].eq(lam)
        return float(at_base.loc[mask, "shortage"].iloc[0])

    checks = {
        ("m0", "stale_stock"): lookup("blend", 0.0, 0.0),
        ("m0", "fresh_stock"): lookup("blend", 0.0, 1.0),
        ("m1", "stale_stock"): lookup("m1", None, 0.0),
        ("m1", "fresh_stock"): lookup("m1", None, 1.0),
    }
    for key, value in checks.items():
        if value != float(reference_table.loc[key]):
            raise RuntimeError(f"Không khớp file 04 ở {key}: {value} so với {reference_table.loc[key]}")
    details.to_csv(FOLDER / f"experiment_1_grid_{cluster}.csv", index=False)
    summary.to_csv(FOLDER / f"experiment_1_grid_summary_{cluster}.csv", index=False)
    print("Đối chiếu với file 04: khớp cả 4 điểm (M0/M1 × tồn chậm/tồn mới).")

    for supply in SUPPLY_RATIOS:
        grid = summary.loc[summary["supply"].eq(supply) & summary["forecast_source"].eq("blend")]
        table = grid.pivot(index="lam", columns="mu", values="shortage")
        print(f"\nTổng đơn vị thiếu, cung {supply:.0%} (hàng: λ, cột: μ)")
        print(table.round(0).astype(int).to_string())
    print(f"\nSố ca được chấm: {len(codes):,}; số mã hàng: {len(set(codes)):,}")
    print(f"Đã lưu experiment_1_grid_{cluster}.csv và experiment_1_grid_summary_{cluster}.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", choices=base.CLUSTERS, default="pilot")
    run(parser.parse_args().cluster)
