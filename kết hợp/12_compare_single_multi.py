"""So sánh đa kỳ (chính) với đơn kỳ (phụ): kiểm tra cài đặt và phân tách hiệu ứng.

Chạy sau khi đã chạy file 04 (và 06 nếu muốn phần Thực nghiệm 2) ở cả hai chế độ.

1. Kiểm tra cài đặt:
   - Tuần đầu mỗi chuỗi phải giống hệt nhau ở hai chế độ (cùng tồn, cùng công thức).
   - Đa kỳ: tồn tuần này = tồn tuần trước + lượng được chia - số bán được.
2. Phân tách: đa kỳ = đơn kỳ (hiệu ứng từng quyết định) + phần tích lũy qua các tuần.
   Mỗi chỉ số có khoảng tin cậy 95% bằng bootstrap ghép cặp theo mã hàng; cùng một
   bộ trọng số bootstrap cho cả hai chế độ, nên phần tích lũy cũng có khoảng tin cậy.
"""
from pathlib import Path
import os

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent / "data" / ("processed_restock" if os.environ.get("STOCK_SOURCE") == "restock" else "processed")
DTYPE = {"external_code": "string"}
CLUSTERS = ("pilot", "cluster_01", "cluster_02")
N_BOOTSTRAP = 5000
SEED = 42
CELLS = [("m0", "fresh_stock"), ("m1", "fresh_stock"), ("m0", "stale_stock"),
         ("m1", "stale_stock"), ("m0", "stale_plus_shipped")]
# Số dương = bớt được đơn vị thiếu.
METRICS = {
    "rq1_m1_benefit_fresh": ("M1 lợi hơn M0 khi tồn mới (RQ1)",
                             lambda p: p["m0", "fresh_stock"] - p["m1", "fresh_stock"]),
    "m1_benefit_stale": ("M1 lợi hơn M0 khi tồn chậm",
                         lambda p: p["m0", "stale_stock"] - p["m1", "stale_stock"]),
    "stock_update_m0": ("Lợi ích cập nhật tồn khi dùng M0",
                        lambda p: p["m0", "stale_stock"] - p["m0", "fresh_stock"]),
    "stock_update_m1": ("Lợi ích cập nhật tồn khi dùng M1",
                        lambda p: p["m1", "stale_stock"] - p["m1", "fresh_stock"]),
    "forecast_minus_stock": ("Dự báo − cập nhật tồn (+ là dự báo hơn)",
                             lambda p: p["m0", "fresh_stock"] - p["m1", "stale_stock"]),
    "rq2_fresh_minus_stale": ("RQ2",
                              lambda p: (p["m0", "fresh_stock"] - p["m1", "fresh_stock"])
                              - (p["m0", "stale_stock"] - p["m1", "stale_stock"])),
    "stock_update_m0_if_shipped_known": ("Độ nhạy: cập nhật tồn (M0) khi đã biết hàng vừa gửi",
                                         lambda p: p["m0", "stale_plus_shipped"]
                                         - p["m0", "fresh_stock"]),
}


def read(name):
    path = FOLDER / name
    if not path.exists():
        raise SystemExit(f"Thiếu {name}. Hãy chạy file tạo ra nó ở cả hai chế độ trước.")
    return pd.read_csv(path, dtype=DTYPE)


def check_implementation(cluster, multi, single):
    keys = ["external_code", "target_week", "retail", "model", "stock_condition"]
    fields = ["stock_used", "fresh_stock", "allocated", "shortage", "ending_stock", "q"]
    if len(multi) != len(single):
        raise RuntimeError(f"{cluster}: hai chế độ có số dòng khác nhau.")
    first = multi.loc[multi["chain_step"].eq(0)].merge(
        single.loc[single["chain_step"].eq(0)], on=keys, suffixes=("_m", "_s"),
        validate="one_to_one")
    bad_first = sum(int((first[f"{f}_m"] != first[f"{f}_s"]).sum()) for f in fields)

    data = multi.sort_values(keys[:1] + keys[2:] + ["chain_step"])
    group = data.groupby(["model", "stock_condition", "external_code", "retail"])
    sold = data["fresh_stock"] + data["allocated"] - data["ending_stock"]
    expected = (group["fresh_stock"].shift() + group["allocated"].shift()
                - sold.groupby([data[c] for c in ["model", "stock_condition",
                                                  "external_code", "retail"]]).shift())
    later = data["chain_step"].gt(0)
    bad_balance = int((data.loc[later, "fresh_stock"] - expected[later]).abs().gt(1e-9).sum())
    changed = int((multi.loc[multi["chain_step"].gt(0), "fresh_stock"].to_numpy()
                   != single.loc[single["chain_step"].gt(0), "fresh_stock"].to_numpy()).sum()) \
        if multi[keys].equals(single[keys]) else np.nan
    if bad_first or bad_balance:
        raise RuntimeError(f"{cluster}: kiểm tra cài đặt thất bại "
                           f"(tuần đầu lệch {bad_first}, cân bằng tồn sai {bad_balance}).")
    return {"cluster": cluster, "first_week_rows": len(first), "first_week_mismatch": bad_first,
            "later_rows": int(later.sum()), "balance_errors": bad_balance,
            "later_rows_with_different_stock": changed}


def by_product(details):
    table = details.pivot_table(index="external_code", columns=["model", "stock_condition"],
                                values="shortage", aggfunc="sum")
    return table.reindex(columns=pd.MultiIndex.from_tuples(CELLS))


def interval(values, weights):
    """values: mỗi mã hàng một số. Trả về (ước lượng, cận dưới, cận trên, tỷ lệ lượt > 0)."""
    boot = weights @ values
    lower, upper = np.quantile(boot, [0.025, 0.975])
    return values.sum(), lower, upper, float(np.mean(boot > 0))


def verdict(lower, upper):
    if lower > 0:
        return "dương rõ"
    if upper < 0:
        return "âm rõ"
    return "chưa phân biệt"


def decompose(cluster, multi, single, rng):
    multi_p, single_p = by_product(multi), by_product(single)
    if not multi_p.index.equals(single_p.index) or multi_p.isna().any().any():
        raise RuntimeError(f"{cluster}: hai chế độ không cùng tập mã hàng.")
    n = len(multi_p)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOTSTRAP)
    rows = []
    for key, (label, formula) in METRICS.items():
        m = formula(multi_p).to_numpy(float)
        s = formula(single_p).to_numpy(float)
        row = {"cluster": cluster, "metric": key, "label": label, "n_products": n}
        for name, values in (("single", s), ("multi", m), ("cumulative", m - s)):
            estimate, lower, upper, share = interval(values, weights)
            row.update({f"{name}_estimate": estimate, f"{name}_ci_lower": lower,
                        f"{name}_ci_upper": upper, f"{name}_verdict": verdict(lower, upper)})
            if name == "multi":
                row["multi_share_positive"] = share
        rows.append(row)
    return rows


def decompose_experiment_2(rng):
    names = {"multi": "experiment_2_pilot.csv", "single": "experiment_2_single_pilot.csv"}
    if not all((FOLDER / name).exists() for name in names.values()):
        return []
    tables = {}
    for mode, name in names.items():
        data = read(name)
        data = data.loc[data["scenario"].eq("unplanned_arrivals")]
        tables[mode] = data.pivot_table(index="external_code", columns="policy",
                                        values="shortage", aggfunc="sum")
    if not tables["multi"].index.equals(tables["single"].index):
        raise RuntimeError("Thực nghiệm 2: hai chế độ không cùng tập mã hàng.")
    n = len(tables["multi"])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOTSTRAP)
    rows = []
    contrasts = {
        "exp2_round_robin_minus_priority": ("TN2: luân phiên − ưu tiên (+ là ưu tiên hơn)",
                                            "round_robin", "priority"),
        "exp2_no_api_minus_full_sync": ("TN2: không API − đồng bộ toàn bộ",
                                        "no_api", "full_sync"),
    }
    for key, (label, left, right) in contrasts.items():
        row = {"cluster": "pilot", "metric": key, "label": label, "n_products": n}
        values = {mode: (t[left] - t[right]).to_numpy(float) for mode, t in tables.items()}
        values["cumulative"] = values["multi"] - values["single"]
        for name in ("single", "multi", "cumulative"):
            estimate, lower, upper, share = interval(values[name], weights)
            row.update({f"{name}_estimate": estimate, f"{name}_ci_lower": lower,
                        f"{name}_ci_upper": upper, f"{name}_verdict": verdict(lower, upper)})
            if name == "multi":
                row["multi_share_positive"] = share
        rows.append(row)
    return rows


def run():
    rng = np.random.default_rng(SEED)
    checks, rows = [], []
    for cluster in CLUSTERS:
        multi = read(f"experiment_1_{cluster}.csv")
        single = read(f"experiment_1_single_{cluster}.csv")
        checks.append(check_implementation(cluster, multi, single))
        rows += decompose(cluster, multi, single, rng)
    rows += decompose_experiment_2(rng)

    checks = pd.DataFrame(checks)
    result = pd.DataFrame(rows)
    checks.to_csv(FOLDER / "comparison_checks.csv", index=False)
    result.to_csv(FOLDER / "comparison_single_multi.csv", index=False)

    print("1) Kiểm tra cài đặt (đạt nếu lệch = 0, sai = 0)")
    print(checks.to_string(index=False))

    def text(row, name):
        return (f'{row[f"{name}_estimate"]:+.0f} '
                f'[{row[f"{name}_ci_lower"]:.0f}, {row[f"{name}_ci_upper"]:.0f}]')

    print("\n2) Phân tách: đa kỳ = đơn kỳ + phần tích lũy (đơn vị thiếu giảm; [khoảng tin cậy 95%])")
    for cluster, part in result.groupby("cluster", sort=False):
        print(f"\n{cluster}")
        table = pd.DataFrame({
            "chỉ số": part["label"],
            "đơn kỳ (phụ)": part.apply(text, axis=1, name="single"),
            "tích lũy": part.apply(text, axis=1, name="cumulative"),
            "đa kỳ (chính)": part.apply(text, axis=1, name="multi"),
            "đa kỳ": part["multi_verdict"],
            "% lượt > 0": (100 * part["multi_share_positive"]).round(0).astype(int),
        })
        print(table.to_string(index=False))
    print("\nĐã lưu comparison_checks.csv và comparison_single_multi.csv.")


if __name__ == "__main__":
    run()
