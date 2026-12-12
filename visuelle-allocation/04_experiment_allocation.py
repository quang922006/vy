"""Thực nghiệm 1: hai dự báo × hai độ mới của tồn kho."""
import argparse
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent / "data" / "processed"
DTYPE = {"external_code": "string"}
STORES = (12, 30)
CLUSTERS = {
    "pilot": STORES,
    "cluster_01": (3, 12, 30, 36),
    "cluster_02": (18, 19, 46, 47),
}
KEYS = ["external_code", "retail", "target_week"]
CASE_KEYS = ["external_code", "target_week"]
INITIAL_STOCK = 4
ARRIVAL_QUANTITY = 2
ARRIVAL_WEEKS = {2, 4, 6, 8, 10}
SUPPLY_RATIO = 0.75


def allocate(forecast, stock, q):
    """Mỗi hàng là một ca, các cột theo thứ tự ưu tiên khi bằng nhu cầu."""
    gap = np.maximum(forecast - stock, 0)
    caps = np.ceil(gap).astype(int)
    n_stores = gap.shape[1]
    priority = np.argsort(-gap, axis=1, kind="stable")
    rows = np.arange(len(q))
    allocation = np.zeros_like(caps)
    remaining = q.copy()

    for store_order in priority.T:
        allotted = np.minimum(remaining, caps[rows, store_order])
        allocation[rows, store_order] = allotted
        remaining -= allotted

    allocation += (remaining // n_stores)[:, None]
    allocation += np.arange(n_stores) < (remaining % n_stores)[:, None]
    if not np.array_equal(allocation.sum(axis=1), q):
        raise RuntimeError("Tổng lượng cấp khác Q.")
    return allocation


def simulate_stock(weekly):
    snapshots = []
    histories = weekly.sort_values("product_age_week").groupby(KEYS[:2], sort=False)
    for (product, store), history in histories:
        current = INITIAL_STOCK
        stale = previous_arrivals = previous_sales = None
        for row in history.itertuples(index=False):
            # Ảnh chụp tại thời điểm ra quyết định, trước tuần mục tiêu.
            snapshots.append((product, store, row.target_week, current, stale,
                              previous_arrivals, previous_sales))
            if pd.isna(row.sales):
                break
            arrivals = ARRIVAL_QUANTITY if row.product_age_week in ARRIVAL_WEEKS else 0
            available = current + arrivals
            if not np.isfinite(row.sales) or row.sales < 0 or row.sales % 1 != 0:
                break
            sold = min(available, int(row.sales))
            stale, current = current, available - sold
            previous_arrivals, previous_sales = arrivals, sold
    return pd.DataFrame(snapshots, columns=KEYS + [
        "fresh_stock", "stale_stock", "known_arrivals", "reported_sales"
    ])


def run(cluster="pilot"):
    stores = CLUSTERS[cluster]
    n_stores = len(stores)
    print(f"Cụm {cluster}: cửa hàng {', '.join(map(str, stores))}; tỷ lệ cung {SUPPLY_RATIO:.0%}")
    weekly = pd.read_csv(FOLDER / f"weekly_sales_{cluster}.csv", dtype=DTYPE)
    observed_sales = weekly["sales"]
    invalid = observed_sales.notna() & (
        ~np.isfinite(observed_sales)
        | observed_sales.lt(0)
        | observed_sales.mod(1).ne(0)
    )
    audit = weekly.loc[invalid, KEYS + ["sales"]]
    audit.to_csv(FOLDER / f"experiment_1_invalid_sales_{cluster}.csv", index=False)
    print(f"Số dòng số bán bất thường trong bảng tuần: {len(audit):,}")
    if not audit.empty:
        print(audit.head(10).to_string(index=False))
    test = pd.read_csv(FOLDER / f"test_m0_m1_{cluster}.csv", dtype=DTYPE)
    for name, frame in (("bảng tuần", weekly), ("bảng dự báo", test)):
        if set(frame["retail"]) != set(stores):
            raise RuntimeError(f"Danh sách cửa hàng trong {name} không khớp cụm {cluster}.")

    test = test.merge(simulate_stock(weekly), on=KEYS, how="left", validate="one_to_one")
    total_cases = len(test[CASE_KEYS].drop_duplicates())
    sales_fields = ["sales", "lag_1", "lag_2", "lag_3"]
    observed = test[sales_fields]
    valid_sales = (
        np.isfinite(observed) & observed.ge(0) & observed.mod(1).eq(0)
    ).all(axis=1)
    usable = test.loc[valid_sales].dropna(subset=[
        "fresh_stock", "stale_stock", "known_arrivals", "reported_sales"
    ])
    store_count = usable.groupby(CASE_KEYS)["retail"].transform("nunique")
    usable = usable.loc[store_count.eq(n_stores)]
    if usable.empty:
        raise RuntimeError("Không có ca đủ dữ liệu ở tất cả cửa hàng trong cụm.")

    wide = usable.pivot(index=CASE_KEYS, columns="retail")
    fields = ["sales", "fresh_stock", "stale_stock", "known_arrivals", "reported_sales",
              "forecast_m0", "forecast_m1", "lag_1", "lag_2", "lag_3"]
    arrays = {name: wide[name].loc[:, list(stores)].to_numpy() for name in fields}
    fresh = arrays["fresh_stock"].astype(int)
    reference = arrays["sales"]
    recent = sum(arrays[name] for name in ("lag_1", "lag_2", "lag_3")) / 3
    q = np.array([ceil(SUPPLY_RATIO * value) for value in recent.sum(axis=1)], dtype=int)

    ids = wide.index.to_frame(index=False)
    ids = ids.loc[ids.index.repeat(n_stores)].reset_index(drop=True)
    ids["retail"] = np.tile(stores, len(wide))
    outputs = []
    for model in ("m0", "m1"):
        forecast = arrays[f"forecast_{model}"]
        for condition in ("fresh_stock", "stale_stock"):
            stock_used = arrays[condition].astype(int)
            allocated = allocate(forecast, stock_used, q)
            outputs.append(ids.assign(
                model=model,
                stock_condition=condition,
                forecast=forecast.ravel(),
                stock_used=stock_used.ravel(),
                fresh_stock=fresh.ravel(),
                known_arrivals=arrays["known_arrivals"].astype(int).ravel(),
                reported_sales=arrays["reported_sales"].astype(int).ravel(),
                reference_sales=reference.ravel(),
                q=np.repeat(q, n_stores),
                allocated=allocated.ravel(),
                shortage=np.maximum(reference - fresh - allocated, 0).ravel(),
                ending_stock=np.maximum(fresh + allocated - reference, 0).ravel(),
            ))

    details = pd.concat(outputs, ignore_index=True)
    summary = details.groupby(["model", "stock_condition"])[
        ["shortage", "ending_stock"]
    ].sum()
    shortage = summary["shortage"]
    fresh_gain = shortage.loc[("m0", "fresh_stock")] - shortage.loc[("m1", "fresh_stock")]
    stale_gain = shortage.loc[("m0", "stale_stock")] - shortage.loc[("m1", "stale_stock")]

    details.to_csv(FOLDER / f"experiment_1_{cluster}.csv", index=False)
    summary.to_csv(FOLDER / f"experiment_1_summary_{cluster}.csv")
    print(f"Số trường hợp được chấm: {len(wide):,}/{total_cases:,}")
    print(summary.to_string())
    print(f"RQ1: {fresh_gain:+.0f}")
    print(f"Lợi ích M1 khi dùng tồn chậm: {stale_gain:+.0f}")
    update_gain = shortage.loc[("m0", "stale_stock")] - shortage.loc[("m0", "fresh_stock")]
    print(f"Lợi ích cập nhật tồn khi dùng M0: {update_gain:+.0f}")
    print(f"Chênh lệch chỉ nâng dự báo trừ chỉ cập nhật tồn: {stale_gain - update_gain:+.0f}")
    print(f"RQ2: {fresh_gain - stale_gain:+.0f}")
    print("Đã lưu kết quả thực nghiệm 1 kèm nhật ký hàng về và số bán mô phỏng.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", choices=CLUSTERS, default="pilot")
    run(parser.parse_args().cluster)

