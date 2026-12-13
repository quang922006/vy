"""Chọn cụm cửa hàng cho Thực nghiệm 1 chỉ dựa trên độ phủ dữ liệu.

Chưa dùng bất kỳ kết quả dự báo hay thiếu hàng nào, nên việc chọn cụm không bị
ảnh hưởng bởi kết quả thực nghiệm. Quy ước ca, độ trễ và mốc chia giống hệt
file 01 và 02.

Một "ca" là một cặp (mã hàng, tuần mục tiêu) mà MỌI cửa hàng trong cụm đều có
số bán và đủ ba tuần lịch sử (lag_1 đến lag_3).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = DATA / "processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

CLUSTER_SIZE = 4
N_CLUSTERS = 5
SEED_STORES = (12, 30)            # cụm đầu tiên mở rộng từ cặp thử nghiệm
TEST_START = pd.Timestamp("2019-01-07")    # như file 02
TRAIN_CUTOFF = pd.Timestamp("2019-01-01")  # như file 02: tuần kết thúc trước mốc này
MIN_TEST_CASES = 2000             # ngưỡng tối thiểu: đặt TRƯỚC khi chạy thực nghiệm
CASE_KEYS = ["external_code", "target_week"]


def build_eligible():
    sales = pd.read_csv(DATA / "raw" / "sales.csv", dtype={"external_code": "string"})
    sales["retail"] = pd.to_numeric(sales["retail"], errors="coerce")
    sales = sales.dropna(subset=["retail"])
    sales["retail"] = sales["retail"].astype(int)
    sales["release_date"] = pd.to_datetime(sales["release_date"], format="%Y-%m-%d", errors="coerce")
    sales = sales.dropna(subset=["external_code", "release_date"])
    if sales.duplicated(["external_code", "retail"]).any():
        raise SystemExit("Có dòng trùng theo mã hàng và cửa hàng.")

    weekly = sales.melt(
        id_vars=["external_code", "retail", "release_date"],
        value_vars=[str(i) for i in range(12)],
        var_name="product_age_week",
        value_name="sales",
    )
    weekly["product_age_week"] = weekly["product_age_week"].astype(int)
    date = weekly["release_date"] + pd.to_timedelta(weekly["product_age_week"] * 7, unit="D")
    weekly["target_week"] = date - pd.to_timedelta(date.dt.day_of_week, unit="D")
    weekly = weekly.sort_values(["external_code", "retail", "product_age_week"])
    history = weekly.groupby(["external_code", "retail"])["sales"]
    for lag in (1, 2, 3):
        weekly[f"lag_{lag}"] = history.shift(lag)
    return weekly.dropna(subset=["sales", "lag_1", "lag_2", "lag_3"])


def coverage_matrix(frame, stores):
    present = frame.assign(present=1).pivot_table(
        index=CASE_KEYS, columns="retail", values="present", aggfunc="max", fill_value=0
    )
    return present.reindex(columns=stores, fill_value=0).astype(bool)


def common(matrix, columns):
    return int(matrix.to_numpy()[:, columns].all(axis=1).sum())


def grow(train, stores, chosen, blocked, size):
    """Thêm lần lượt cửa hàng làm tăng nhiều nhất số ca chung (tham lam)."""
    chosen = list(chosen)
    values = train.to_numpy()
    if not chosen:
        chosen = [int(np.argmax([values[:, j].sum() if j not in blocked else -1
                                 for j in range(len(stores))]))]
    while len(chosen) < size:
        best, best_count = None, -1
        for j in range(len(stores)):
            if j in chosen or j in blocked:
                continue
            count = int(values[:, chosen + [j]].all(axis=1).sum())
            if count > best_count:
                best, best_count = j, count
        if best is None:
            raise SystemExit("Không đủ cửa hàng còn lại để lập cụm.")
        chosen.append(best)
    return chosen


def run():
    eligible = build_eligible()
    stores = sorted(eligible["retail"].unique().tolist())
    week_end = eligible["target_week"] + pd.Timedelta(days=6)
    train_frame = eligible.loc[week_end < TRAIN_CUTOFF]
    test_frame = eligible.loc[eligible["target_week"] >= TEST_START]
    train = coverage_matrix(train_frame, stores)
    test = coverage_matrix(test_frame, stores)
    print(f"Số cửa hàng: {len(stores)}; ca giai đoạn trước kiểm tra (một cửa hàng trở lên): "
          f"{len(train):,}; ca giai đoạn kiểm tra: {len(test):,}")

    per_store = pd.DataFrame({
        "retail": stores,
        "train_cases": train.sum(axis=0).to_numpy(),
        "test_cases": test.sum(axis=0).to_numpy(),
    })
    per_store.to_csv(OUTPUT / "store_coverage.csv", index=False)

    if all(store in stores for store in SEED_STORES):
        pair = [stores.index(s) for s in SEED_STORES]
        print(f"Đối chiếu cặp {SEED_STORES}: {common(test, pair):,} ca kiểm tra "
              "(phải bằng mẫu số 'Số trường hợp được chấm' file 04 đã in: 6,985).")
    else:
        raise SystemExit(f"Thiếu dữ liệu của cửa hàng {SEED_STORES}.")

    rows, blocked = [], set()
    for number in range(1, N_CLUSTERS + 1):
        seed = pair if number == 1 else []
        try:
            chosen = grow(train, stores, seed, blocked, CLUSTER_SIZE)
        except SystemExit:
            print(f"Dừng ở cụm {number}: hết cửa hàng.")
            break
        blocked.update(chosen)
        mask = test.to_numpy()[:, chosen].all(axis=1)
        n_test = int(mask.sum())
        rows.append({
            "cluster": number,
            "stores": " ".join(str(stores[j]) for j in sorted(chosen)),
            "train_cases": common(train, chosen),
            "test_cases": n_test,
            "test_products": int(test.index[mask].get_level_values("external_code").nunique()),
            "meets_threshold": n_test >= MIN_TEST_CASES,
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "cluster_selection.csv", index=False)
    print(result.to_string(index=False))
    eligible_clusters = int(result["meets_threshold"].sum())
    print(f"\nSố cụm đủ ngưỡng {MIN_TEST_CASES:,} ca kiểm tra: {eligible_clusters}/{len(result)}")
    print(f"Đã lưu store_coverage.csv và cluster_selection.csv vào {OUTPUT}")


if __name__ == "__main__":
    run()