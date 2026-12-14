"""Bootstrap theo mã hàng cho lưới λ × μ của file 08, kèm bản đồ nhiệt.

Mỗi lượt bootstrap lấy mẫu lại các mã hàng (có hoàn lại) và cộng lại đơn vị
thiếu của từng ô trong lưới, nên mọi chỉ số bên dưới đều ghép cặp theo mã hàng.
"""
import argparse
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent / "data" / ("processed_restock" if os.environ.get("STOCK_SOURCE") == "restock" else "processed")
N_BOOTSTRAP = 5000
SEED = 42

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cluster", choices=("pilot", "cluster_01", "cluster_02"), default="pilot")
parser.add_argument("--mode", choices=("multi", "single"), default="multi",
                    help="multi = đa kỳ (chính), single = đơn kỳ (phụ).")
args = parser.parse_args()
cluster = args.cluster
suffix = "" if args.mode == "multi" else "_single"
mode_label = "đa kỳ" if args.mode == "multi" else "đơn kỳ"
print(f"Cụm: {cluster}; chế độ: {args.mode}")

details = pd.read_csv(
    FOLDER / f"experiment_1{suffix}_grid_{cluster}.csv",
    dtype={"external_code": "string", "index": "string"},
)
# Bản 08 cũ đặt tên cột mã hàng là "index"; đổi lại để chạy được với cả hai bản.
details = details.rename(columns={"index": "external_code"})
details["external_code"] = details["external_code"].astype("string")
grid = details.loc[details["forecast_source"].eq("blend")]
lams = sorted(grid["lam"].unique())
mus = sorted(grid["mu"].unique())
n_lam, n_mu = len(lams), len(mus)

rng = np.random.default_rng(SEED)
rows = []
heatmaps = {}


def add(supply, metric, lam, mu, series, headline=False):
    """series[0] là ước lượng điểm, series[1:] là các lượt bootstrap."""
    finite = series[1:][np.isfinite(series[1:])]
    lower, upper = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
    rows.append({"supply": supply, "metric": metric, "lam": lam, "mu": mu,
                 "estimate": series[0], "ci_95_lower": lower, "ci_95_upper": upper,
                 "headline": headline})


for supply, frame in grid.groupby("supply"):
    wide = frame.pivot_table(index="external_code", columns=["lam", "mu"],
                             values="shortage", aggfunc="sum")
    wide = wide.reindex(columns=pd.MultiIndex.from_product([lams, mus]))
    if wide.empty or wide.isna().any().any():
        raise SystemExit(f"Lưới thiếu ô ở mức cung {supply}.")
    values = wide.to_numpy(dtype=float)
    n_products = len(values)

    # Hàng 0 là mẫu gốc; các hàng sau là các lượt bootstrap (đa thức = lấy mẫu có hoàn lại).
    weights = rng.multinomial(n_products, np.full(n_products, 1 / n_products), size=N_BOOTSTRAP)
    totals = np.vstack([values.sum(axis=0), weights @ values]).reshape(-1, n_lam, n_mu)

    gain = totals[:, :1, :1] - totals                       # mức giảm thiếu so với (λ=0, μ=0)
    interaction = gain - gain[:, :, :1] - gain[:, :1, :]    # lợi ích kết hợp - tổng hai lợi ích riêng
    with np.errstate(divide="ignore", invalid="ignore"):
        forecast_share = gain[:, :, 0] / gain[:, -1:, 0]    # phần khoảng cách dự báo đã thu hẹp
        stock_share = gain[:, 0, :] / gain[:, 0, -1:]       # phần khoảng cách tồn đã thu hẹp

    last_l, last_m = n_lam - 1, n_mu - 1
    for i, lam in enumerate(lams):
        for j, mu in enumerate(mus):
            if i == 0 and j == 0:
                continue
            add(supply, "gain", lam, mu, gain[:, i, j],
                headline=(i, j) in {(last_l, 0), (0, last_m), (last_l, last_m)})
            if i > 0 and j > 0:
                add(supply, "interaction", lam, mu, interaction[:, i, j],
                    headline=(i, j) == (last_l, last_m))
    for i in range(1, n_lam):
        add(supply, "forecast_share_of_max_gap", lams[i], 0.0, forecast_share[:, i])
    for j in range(1, n_mu):
        add(supply, "stock_share_of_max_gap", 0.0, mus[j], stock_share[:, j])
    if lams == mus:
        # Cùng một liều d cho mỗi can thiệp: dự báo hơn tồn bao nhiêu đơn vị.
        for i in range(1, n_lam):
            add(supply, "forecast_minus_stock_same_dose", lams[i], mus[i],
                gain[:, i, 0] - gain[:, 0, i], headline=(i == last_l))

    # Tỷ giá: liều dự báo λ* cho mức giảm thiếu bằng cập nhật tồn đầy đủ (μ = 1).
    # Nội suy tuyến tính trên đường cong lợi ích dự báo; đường lõm thì λ* thật nhỏ hơn.
    equivalent = np.full(len(gain), np.nan)
    for b in range(len(gain)):
        curve = np.maximum.accumulate(gain[b, :, 0])
        target = gain[b, 0, last_m]
        if curve[-1] > 0 and 0 <= target <= curve[-1]:
            equivalent[b] = np.interp(target, curve, lams)
    add(supply, "lambda_equivalent_to_full_stock_update", np.nan, 1.0, equivalent, headline=True)

    heatmaps[supply] = gain[0]

summary = pd.DataFrame(rows)
result_file = FOLDER / f"experiment_1{suffix}_grid_bootstrap_{cluster}.csv"
summary.drop(columns="headline").to_csv(result_file, index=False)

fig, axes = plt.subplots(1, len(heatmaps), figsize=(5.2 * len(heatmaps), 4.6), squeeze=False)
for ax, (supply, matrix) in zip(axes[0], heatmaps.items()):
    image = ax.imshow(matrix, origin="lower", cmap="YlGnBu", aspect="auto")
    ax.contour(np.arange(n_mu), np.arange(n_lam), matrix, levels=4, colors="white", linewidths=1)
    for i in range(n_lam):
        for j in range(n_mu):
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="black" if matrix[i, j] < 0.6 * matrix.max() else "white")
    ax.set_xticks(range(n_mu), [f"{m:g}" for m in mus])
    ax.set_yticks(range(n_lam), [f"{x:g}" for x in lams])
    ax.set_xlabel("μ (liều cập nhật tồn)")
    ax.set_ylabel("λ (liều nâng cấp dự báo)")
    ax.set_title(f"Mức giảm thiếu hàng ({mode_label}), cung {supply:.0%}")
    fig.colorbar(image, ax=ax, shrink=0.85, label="đơn vị thiếu giảm")
fig.tight_layout()
figure_file = FOLDER / f"experiment_1{suffix}_grid_heatmap_{cluster}.png"
fig.savefig(figure_file, dpi=160)

print(f"Số mã hàng: {n_products:,}; số lượt bootstrap: {N_BOOTSTRAP:,}")
headline = summary.loc[summary["headline"]].drop(columns="headline")
print(headline.round(2).to_string(index=False))
print(f"\nĐã lưu: {result_file}\nĐã lưu: {figure_file}")
