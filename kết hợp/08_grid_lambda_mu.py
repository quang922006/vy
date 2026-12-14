"""Thực nghiệm 1 mở rộng (KẾT HỢP): lưới liều dự báo λ × liều tồn μ × tỷ lệ cung.

--mode multi (mặc định) chạy đa kỳ; --mode single chạy đơn kỳ, file có hậu tố _single.

Chạy sau file 04. Tái dùng đúng tập chuỗi, quy tắc chia hàng và hàm mô phỏng
nối tiếp của file 04, nên các điểm λ = 0 / μ = 0 / μ = 1 phải trùng bảng tổng
hợp của file 04.

Mỗi ô của lưới là một lần chạy đa kỳ riêng: tồn cuối tuần của ô nào thì mang
sang tuần sau của chính ô đó. Tồn thuật toán nhìn thấy là
(1 - μ) × tồn chậm 1 tuần + μ × tồn đúng, cả hai lấy trên cùng quỹ đạo.
"""
from importlib.util import module_from_spec, spec_from_file_location
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

source = Path(__file__).with_name("04_experiment_allocation.py")
spec = spec_from_file_location("experiment_allocation", source)
base = module_from_spec(spec)
spec.loader.exec_module(base)

FOLDER = base.FOLDER
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # liều dự báo: 0 = trung bình trượt, 1 = hoàn hảo
MUS = (0.0, 0.25, 0.5, 0.75, 1.0)       # liều tồn: 0 = tồn chậm, 1 = tồn mới
SUPPLY_RATIOS = (0.5, 0.75, 1.0)


def shortage_by_product(chains, forecast, q, mu, carry):
    """Chạy mô phỏng (đa kỳ hoặc đơn kỳ) rồi cộng đơn vị thiếu theo mã hàng."""
    result = base.simulate(chains, forecast, q, lag=1, mu=mu, carry=carry)
    return base.shortage_by_product(chains, result)


def run(cluster="pilot", mode="multi"):
    suffix, carry = base.MODES[mode]
    print(f"Cụm: {cluster}; chế độ: {mode}")
    chains = base.load_chains(cluster)
    arrays = chains["arrays"]
    reference = arrays["sales"]

    pieces = []
    for supply in SUPPLY_RATIOS:
        q = base.supply(chains, supply)
        for mu in MUS:
            for lam in LAMBDAS:
                forecast = (1 - lam) * arrays["forecast_m0"] + lam * reference
                result = shortage_by_product(chains, forecast, q, mu, carry)
                pieces.append(result.rename("shortage").reset_index().assign(
                    supply=supply, forecast_source="blend", lam=lam, mu=mu))
            # Điểm thực tế: LightGBM (M1), đánh dấu lên lưới.
            if mu in (0.0, 1.0):
                result = shortage_by_product(chains, arrays["forecast_m1"], q, mu, carry)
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
    reference_table = pd.read_csv(FOLDER / f"experiment_1{suffix}_summary_{cluster}.csv")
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
    details.to_csv(FOLDER / f"experiment_1{suffix}_grid_{cluster}.csv", index=False)
    summary.to_csv(FOLDER / f"experiment_1{suffix}_grid_summary_{cluster}.csv", index=False)
    print("Đối chiếu với file 04: khớp cả 4 điểm (M0/M1 × tồn chậm/tồn mới).")

    for supply in SUPPLY_RATIOS:
        grid = summary.loc[summary["supply"].eq(supply) & summary["forecast_source"].eq("blend")]
        table = grid.pivot(index="lam", columns="mu", values="shortage")
        print(f"\nTổng đơn vị thiếu, cung {supply:.0%} (hàng: λ, cột: μ)")
        print(table.round(0).astype(int).to_string())
    print(f"\nSố ca được chấm: {chains['chain_cases']:,}; số mã hàng: {len(chains['codes']):,}")
    print(f"Đã lưu experiment_1{suffix}_grid_{cluster}.csv và experiment_1{suffix}_grid_summary_{cluster}.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", choices=base.CLUSTERS, default="pilot")
    parser.add_argument("--mode", choices=base.MODES, default="multi")
    args = parser.parse_args()
    run(args.cluster, args.mode)
