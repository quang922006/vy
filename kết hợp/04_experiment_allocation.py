"""Thực nghiệm 1 (KẾT HỢP): hai dự báo × hai độ mới của tồn kho.

Một hàm mô phỏng, hai chế độ (tham số --mode):

multi (CHÍNH, mặc định) - đa kỳ trong mùa, cách A:
- Bảng tồn mô phỏng (simulate_stock) chỉ dùng để lấy tồn ĐẦU CHUỖI, tức tuần
  kiểm tra đầu tiên của mỗi mã hàng.
- Từ tuần thứ hai trở đi, tồn đầu tuần = tồn cuối tuần trước của CHÍNH phương án:
      có hàng = tồn + lượng được chia
      bán     = min(có hàng, số bán thật)
      tồn sau = có hàng - bán
  Lịch hàng về cố định không còn được cộng: lượng chia Q là nguồn bổ sung duy nhất.
- Mỗi phương án (M0/M1 × tồn mới/chậm) có quỹ đạo tồn riêng.
- Tồn chậm = tồn đếm được đầu tuần trước của chính quỹ đạo đó.
- Cách A: dự báo M0/M1 và lượng Q vẫn tính từ số bán thật.

single (PHỤ) - đơn kỳ, dùng để kiểm tra và phân tách:
- Mỗi tuần lấy lại tồn từ bảng mô phỏng, kết quả chia hàng không mang sang tuần
  sau. Cho đúng kết quả của bộ code đơn kỳ gốc trên cùng tập ca.
- File kết quả có thêm hậu tố "_single".

Một mã hàng là một chuỗi các tuần liên tục. Nếu chuỗi đứt (một tuần bị loại
vì thiếu hoặc lỗi dữ liệu) thì các tuần sau chỗ đứt bị bỏ ở cả hai chế độ.
"""
import argparse
from math import ceil
from pathlib import Path
import os

import numpy as np
import pandas as pd

# STOCK_SOURCE=sim (mặc định): tồn mô phỏng theo giả định 4 ban đầu, +2 theo lịch.
# STOCK_SOURCE=restock: tồn mở đầu và lịch nhập lấy từ data/raw/restocks.csv;
# mọi kết quả ghi vào data/processed_restock nên không đè kết quả cũ.
STOCK_SOURCE = os.environ.get("STOCK_SOURCE", "sim")
if STOCK_SOURCE not in ("sim", "restock"):
    raise RuntimeError(f"STOCK_SOURCE không hợp lệ: {STOCK_SOURCE}")
FOLDER = Path(__file__).resolve().parent / "data" / ("processed_restock" if os.environ.get("STOCK_SOURCE") == "restock" else "processed")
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
STOCK_FIELDS = ["fresh_stock", "stale_stock", "known_arrivals", "reported_sales"]
ARRAY_FIELDS = ["sales", "forecast_m0", "forecast_m1", "lag_1", "lag_2", "lag_3",
                *STOCK_FIELDS]
# Cách thuật toán nhìn tồn: (độ trễ tuần, có cộng hàng đã gửi kể từ lần đếm không).
STOCK_VIEWS = {
    "fresh_stock": (0, False),
    "stale_stock": (1, False),
    # Kiểm tra độ nhạy: tồn chậm nhưng đã cộng hàng mình vừa gửi tuần trước.
    "stale_plus_shipped": (1, True),
}
# Chế độ chạy: hậu tố tên file kết quả và có mang tồn sang tuần sau hay không.
MODES = {"multi": ("", True), "single": ("_single", False)}


def tag(mode):
    """Hậu tố tên file của chế độ: '' cho đa kỳ, '_single' cho đơn kỳ."""
    return MODES[mode][0]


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


def stock_plan(weekly):
    """Tồn mở đầu và lượng nhập theo tuần tuổi của từng cặp (mã hàng, cửa hàng).

    STOCK_SOURCE=sim (mặc định): giả định cũ, mở đầu INITIAL_STOCK, nhập
    ARRIVAL_QUANTITY ở các tuần tuổi ARRIVAL_WEEKS.
    STOCK_SOURCE=restock: lấy từ data/raw/restocks.csv (mỗi dòng là một lần nhập
    theo tuần ISO). Hàng nhập trước ngày ra mắt là tồn mở đầu; hàng nhập ở tuần
    tuổi k cộng vào tuần k; hàng nhập sau tuần tuổi cuối cùng không dùng tới.
    """
    if STOCK_SOURCE == "sim":
        schedule = {age: ARRIVAL_QUANTITY for age in ARRIVAL_WEEKS}
        return lambda product, store: (INITIAL_STOCK, schedule)
    source = Path(__file__).resolve().parent / "data" / "raw" / "restocks.csv"
    restocks = pd.read_csv(source, dtype=DTYPE)
    monday = pd.to_datetime(
        restocks["year"].astype(str) + "-W" + restocks["week"].astype(str).str.zfill(2) + "-1",
        format="%G-W%V-%u",
    )
    release = weekly[["external_code", "retail", "release_date"]].drop_duplicates(
        ["external_code", "retail"])
    restocks = restocks.assign(monday=monday).merge(
        release, on=["external_code", "retail"], how="inner")
    age = (restocks["monday"] - pd.to_datetime(restocks["release_date"])).dt.days // 7
    restocks["age"] = age.clip(lower=-1)
    totals = restocks.groupby(["external_code", "retail", "age"])["qty"].sum()
    plan = {}
    for (product, store, week_age), quantity in totals.items():
        entry = plan.setdefault((product, store), [0, {}])
        if week_age < 0:
            entry[0] += int(quantity)
        else:
            entry[1][int(week_age)] = int(quantity)
    return lambda product, store: tuple(plan.get((product, store), (0, {})))


def simulate_stock(weekly):
    """Bảng tồn mô phỏng như bản đơn kỳ. Ở bản đa kỳ chỉ dùng cho tồn đầu chuỗi."""
    snapshots = []
    histories = weekly.sort_values("product_age_week").groupby(KEYS[:2], sort=False)
    plan = stock_plan(weekly)
    for (product, store), history in histories:
        current, schedule = plan(product, store)
        stale = previous_arrivals = previous_sales = None
        for row in history.itertuples(index=False):
            # Ảnh chụp tại thời điểm ra quyết định, trước tuần mục tiêu.
            snapshots.append((product, store, row.target_week, current, stale,
                              previous_arrivals, previous_sales))
            if pd.isna(row.sales):
                break
            arrivals = schedule.get(row.product_age_week, 0)
            available = current + arrivals
            if not np.isfinite(row.sales) or row.sales < 0 or row.sales % 1 != 0:
                break
            sold = min(available, int(row.sales))
            stale, current = current, available - sold
            previous_arrivals, previous_sales = arrivals, sold
    return pd.DataFrame(snapshots, columns=KEYS + [
        "fresh_stock", "stale_stock", "known_arrivals", "reported_sales"
    ])


def load_chains(cluster="pilot", extra=None, extra_fields=()):
    """Dựng chuỗi tuần liên tục của từng mã hàng trong tập kiểm tra.

    Trả về mảng dạng (mã hàng × bước trong chuỗi × cửa hàng); ô không dùng là NaN.
    `extra` là bảng có cột KEYS + extra_fields để ghép thêm (file 10 dùng).
    """
    stores = CLUSTERS[cluster]
    weekly = pd.read_csv(FOLDER / f"weekly_sales_{cluster}.csv", dtype=DTYPE)
    test = pd.read_csv(FOLDER / f"test_m0_m1_{cluster}.csv", dtype=DTYPE)
    for name, frame in (("bảng tuần", weekly), ("bảng dự báo", test)):
        if set(frame["retail"]) != set(stores):
            raise RuntimeError(f"Danh sách cửa hàng trong {name} không khớp cụm {cluster}.")

    test = test.merge(simulate_stock(weekly), on=KEYS, how="left", validate="one_to_one")
    if extra is not None:
        test = test.merge(extra, on=KEYS, how="left", validate="one_to_one")
    total_cases = len(test[CASE_KEYS].drop_duplicates())

    observed = test[["sales", "lag_1", "lag_2", "lag_3"]]
    valid = (np.isfinite(observed) & observed.ge(0) & observed.mod(1).eq(0)).all(axis=1)
    usable = test.loc[valid].dropna(subset=STOCK_FIELDS + list(extra_fields))
    usable = usable.loc[usable.groupby(CASE_KEYS)["retail"].transform("nunique").eq(len(stores))]
    if usable.empty:
        raise RuntimeError("Không có ca đủ dữ liệu ở tất cả cửa hàng trong cụm.")

    wide = usable.pivot(index=CASE_KEYS, columns="retail").sort_index()
    cases = wide.index.to_frame(index=False)
    week = pd.to_datetime(cases["target_week"])
    days = week.groupby(cases["external_code"]).diff().dt.days
    broken = (days.notna() & days.ne(7)).groupby(cases["external_code"]).cumsum().gt(0)
    keep = ~broken.to_numpy()
    wide, cases = wide.loc[keep], cases.loc[keep].reset_index(drop=True)

    product, codes = pd.factorize(cases["external_code"])
    step = cases.groupby("external_code").cumcount().to_numpy()
    n_products, n_steps, n_stores = len(codes), step.max() + 1, len(stores)
    active = np.zeros((n_products, n_steps), dtype=bool)
    active[product, step] = True
    weeks = np.full((n_products, n_steps), None, dtype=object)
    weeks[product, step] = cases["target_week"].to_numpy(dtype=object)
    arrays = {}
    for name in ARRAY_FIELDS + list(extra_fields):
        grid = np.full((n_products, n_steps, n_stores), np.nan)
        grid[product, step] = wide[name].loc[:, list(stores)].to_numpy(dtype=float)
        arrays[name] = grid
    return {
        "stores": stores, "codes": codes.to_numpy(dtype=object), "weeks": weeks,
        "active": active, "arrays": arrays, "total_cases": total_cases,
        "usable_cases": len(keep), "chain_cases": int(keep.sum()),
    }


def supply(chains, ratio):
    """Q của từng ca: giống bản đơn kỳ, tính từ số bán thật 3 tuần trước."""
    arrays, active = chains["arrays"], chains["active"]
    recent = ((arrays["lag_1"] + arrays["lag_2"] + arrays["lag_3"]) / 3).sum(axis=2)
    q = np.zeros(active.shape, dtype=int)
    q[active] = [ceil(ratio * value) for value in recent[active]]
    return q


def simulate(chains, forecast, q, lag=1, mu=0.0, add_shipped=False, carry=True):
    """Chạy các tuần của mọi chuỗi.

    carry=True (đa kỳ): tồn cuối tuần thành tồn đầu tuần sau.
    carry=False (đơn kỳ): mỗi tuần lấy lại tồn từ bảng mô phỏng, nên kết quả
    chia hàng tuần trước không ảnh hưởng tuần này.
    Tồn thuật toán nhìn thấy = (1 - mu) * tồn trễ `lag` tuần + mu * tồn đúng.
    Hai ô đầu của các mảng lịch sử là tuần -2, -1 lấy từ bảng tồn mô phỏng.
    """
    arrays, active = chains["arrays"], chains["active"]
    n_products, n_steps, n_stores = arrays["sales"].shape
    shape = (n_products, n_steps + 3, n_stores)
    actual, inflow, sold = (np.full(shape, np.nan) for _ in range(3))
    actual[:, 2] = arrays["fresh_stock"][:, 0]
    actual[:, 1] = arrays["stale_stock"][:, 0]
    if "stock_lag2" in arrays:
        actual[:, 0] = arrays["stock_lag2"][:, 0]
    inflow[:, 1] = arrays["known_arrivals"][:, 0]
    sold[:, 1] = arrays["reported_sales"][:, 0]

    names = ("stock_used", "actual_stock", "known_arrivals", "reported_sales",
             "allocated", "shortage", "ending_stock")
    out = {name: np.full((n_products, n_steps, n_stores), np.nan) for name in names}
    for k in range(n_steps):
        rows, now = active[:, k], k + 2
        if not carry:
            # Đơn kỳ: bỏ quỹ đạo của phương án, dùng lại bảng tồn mô phỏng của tuần này.
            actual[rows, now] = arrays["fresh_stock"][rows, k]
            actual[rows, now - 1] = arrays["stale_stock"][rows, k]
            actual[rows, now - 2] = (arrays["stock_lag2"][rows, k]
                                     if "stock_lag2" in arrays else np.nan)
            inflow[rows, now - 1] = arrays["known_arrivals"][rows, k]
            inflow[rows, now - 2] = np.nan
            sold[rows, now - 1] = arrays["reported_sales"][rows, k]
        current = actual[rows, now]
        if lag == 0:
            stale = current
        else:
            stale = actual[rows, now - lag]
            if add_shipped:
                stale = stale + inflow[rows, now - lag:now].sum(axis=1)
        seen = (1 - mu) * stale + mu * current
        if np.isnan(seen).any():
            raise RuntimeError(f"Thiếu tồn lịch sử cho độ trễ {lag} tuần.")

        demand = arrays["sales"][rows, k]
        allocated = allocate(forecast[rows, k], seen, q[rows, k])
        available = current + allocated
        sold_now = np.minimum(available, demand)
        ending = available - sold_now

        out["stock_used"][rows, k] = seen
        out["actual_stock"][rows, k] = current
        out["known_arrivals"][rows, k] = inflow[rows, now - 1]
        out["reported_sales"][rows, k] = sold[rows, now - 1]
        out["allocated"][rows, k] = allocated
        out["shortage"][rows, k] = demand - sold_now
        out["ending_stock"][rows, k] = ending
        # Nối sang tuần sau (đa kỳ). Ở đơn kỳ các giá trị này bị ghi đè ở tuần sau.
        actual[rows, now + 1] = ending
        inflow[rows, now] = allocated
        sold[rows, now] = sold_now
    return out


def shortage_by_product(chains, result):
    """Tổng đơn vị thiếu cả chuỗi của từng mã hàng."""
    total = np.nansum(result["shortage"], axis=(1, 2))
    return pd.Series(total, index=pd.Index(chains["codes"], name="external_code"))


def season_end_stock(chains, result):
    """Tồn còn lại sau tuần cuối của mỗi chuỗi."""
    last = chains["active"].sum(axis=1) - 1
    rows = np.arange(len(last))
    return float(result["ending_stock"][rows, last].sum())


def to_frame(chains, columns):
    """Trải các mảng (mã hàng × bước × cửa hàng) thành bảng dài."""
    product, step = np.nonzero(chains["active"])
    n_stores = len(chains["stores"])
    frame = pd.DataFrame({
        "external_code": np.repeat(chains["codes"][product], n_stores),
        "target_week": np.repeat(chains["weeks"][product, step], n_stores),
        "retail": np.tile(chains["stores"], len(product)),
        "chain_step": np.repeat(step, n_stores),
    })
    for name, values in columns.items():
        if values.ndim == 2:
            frame[name] = np.repeat(values[product, step], n_stores)
        else:
            frame[name] = values[product, step].ravel()
    return frame


def run(cluster="pilot", mode="multi"):
    stores = CLUSTERS[cluster]
    suffix, carry = MODES[mode]
    print(f"Cụm {cluster}: cửa hàng {', '.join(map(str, stores))}; tỷ lệ cung {SUPPLY_RATIO:.0%}")
    print("Chế độ: ĐA KỲ (chính), tồn cuối tuần được mang sang tuần sau." if carry
          else "Chế độ: ĐƠN KỲ (phụ), mỗi tuần lấy lại tồn từ bảng mô phỏng.")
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

    chains = load_chains(cluster)
    arrays = chains["arrays"]
    q = supply(chains, SUPPLY_RATIO)
    lengths = chains["active"].sum(axis=1)

    outputs, rows = [], []
    for model in ("m0", "m1"):
        forecast = arrays[f"forecast_{model}"]
        for condition, (lag, add_shipped) in STOCK_VIEWS.items():
            result = simulate(chains, forecast, q, lag=lag, add_shipped=add_shipped,
                              carry=carry)
            outputs.append(to_frame(chains, {
                "forecast": forecast,
                "stock_used": result["stock_used"],
                "fresh_stock": result["actual_stock"],
                "known_arrivals": result["known_arrivals"],
                "reported_sales": result["reported_sales"],
                "reference_sales": arrays["sales"],
                "q": q,
                "allocated": result["allocated"],
                "shortage": result["shortage"],
                "ending_stock": result["ending_stock"],
            }).assign(model=model, stock_condition=condition))
            rows.append({"model": model, "stock_condition": condition,
                         "shortage": np.nansum(result["shortage"]),
                         "ending_stock": np.nansum(result["ending_stock"]),
                         "season_end_stock": season_end_stock(chains, result)})

    details = pd.concat(outputs, ignore_index=True)
    order = ["external_code", "target_week", "retail", "chain_step", "model", "stock_condition"]
    details = details[order + [c for c in details.columns if c not in order]]
    summary = pd.DataFrame(rows).set_index(["model", "stock_condition"])
    shortage = summary["shortage"]
    fresh_gain = shortage.loc[("m0", "fresh_stock")] - shortage.loc[("m1", "fresh_stock")]
    stale_gain = shortage.loc[("m0", "stale_stock")] - shortage.loc[("m1", "stale_stock")]
    update_gain = shortage.loc[("m0", "stale_stock")] - shortage.loc[("m0", "fresh_stock")]
    shipped_gain = shortage.loc[("m0", "stale_plus_shipped")] - shortage.loc[("m0", "fresh_stock")]

    details.to_csv(FOLDER / f"experiment_1{suffix}_{cluster}.csv", index=False)
    summary.to_csv(FOLDER / f"experiment_1{suffix}_summary_{cluster}.csv")
    print(f"Số trường hợp được chấm: {chains['chain_cases']:,}/{chains['total_cases']:,} "
          f"(bỏ {chains['usable_cases'] - chains['chain_cases']:,} ca sau chỗ đứt chuỗi)")
    print(f"Số chuỗi (mã hàng): {len(lengths):,}; độ dài chuỗi trung bình {lengths.mean():.1f} tuần")
    print(summary.to_string())
    print(f"RQ1: {fresh_gain:+.0f}")
    print(f"Lợi ích M1 khi dùng tồn chậm: {stale_gain:+.0f}")
    print(f"Lợi ích cập nhật tồn khi dùng M0: {update_gain:+.0f}")
    print(f"Chênh lệch chỉ nâng dự báo trừ chỉ cập nhật tồn: {stale_gain - update_gain:+.0f}")
    print(f"RQ2: {fresh_gain - stale_gain:+.0f}")
    print(f"Độ nhạy: lợi ích cập nhật tồn khi tồn chậm đã cộng hàng vừa gửi (M0): {shipped_gain:+.0f}")
    print(f"Đã lưu experiment_1{suffix}_{cluster}.csv và experiment_1{suffix}_summary_{cluster}.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", choices=CLUSTERS, default="pilot")
    parser.add_argument("--mode", choices=MODES, default="multi")
    args = parser.parse_args()
    run(args.cluster, args.mode)
