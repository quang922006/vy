"""Thực nghiệm 2 (KẾT HỢP): so sánh các chính sách xác nhận tồn qua API POS cục bộ.

--mode single (phụ): mỗi tuần lấy lại tồn từ bảng mô phỏng, hàng về ngoài kế hoạch
chỉ tồn tại trong tuần đó, file có hậu tố _single.

--mode multi (chính, mặc định), khác bản đơn kỳ:
- Mỗi chính sách (no_api, round_robin, priority, full_sync) có quỹ đạo tồn riêng,
  tồn cuối tuần được mang sang tuần sau.
- Hàng về ngoài kế hoạch (kịch bản unplanned_arrivals) nằm lại trong kho và
  được bán ở các tuần sau, thay vì biến mất cuối tuần.
- Tồn ước tính (khi không gọi API) = tồn đếm được đầu tuần trước + hàng đã chia
  tuần trước - số bán đã báo cáo tuần trước. Nó chỉ sai đúng phần hàng về ngoài
  kế hoạch của tuần hiện tại; tuần sau lần đếm trễ sẽ phát hiện phần này.
- Các tuần được chạy theo thứ tự lịch; mỗi tuần một lần gọi API trả tồn của mọi
  mã hàng ở một cửa hàng, nên ngân sách API giữ nguyên như bản đơn kỳ.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

import numpy as np
import pandas as pd

# Tên file 04 bắt đầu bằng chữ số, nên nạp module theo đường dẫn.
source = Path(__file__).with_name("04_experiment_allocation.py")
spec = spec_from_file_location("experiment_allocation", source)
allocation_model = module_from_spec(spec)
spec.loader.exec_module(allocation_model)

FOLDER = allocation_model.FOLDER
STORES = allocation_model.STORES
allocate = allocation_model.allocate
SHOCK_RATE = 0.20
SHOCK_QUANTITY = 2
POLICIES = ("no_api", "round_robin", "priority", "full_sync")


def load_chains():
    chains = allocation_model.load_chains("pilot")
    arrays = chains["arrays"]
    # Ở đầu chuỗi, tồn ước tính từ bảng mô phỏng phải bằng tồn mới.
    estimated = arrays["stale_stock"] + arrays["known_arrivals"] - arrays["reported_sales"]
    start = chains["active"][:, 0]
    if not np.array_equal(estimated[start, 0], arrays["fresh_stock"][start, 0]):
        raise RuntimeError("Sai cân bằng tồn ở đầu chuỗi.")
    return chains


def run(mode="multi"):
    suffix, carry = allocation_model.MODES[mode]
    print(f"Chế độ: {mode}")
    chains = load_chains()
    arrays, active, codes = chains["arrays"], chains["active"], chains["codes"]
    n_products, _, n_stores = arrays["sales"].shape
    forecast = arrays["forecast_m1"]
    q_all = allocation_model.supply(chains, allocation_model.SUPPLY_RATIO)

    # Gom các bước của mọi chuỗi theo tuần lịch.
    product, step = np.nonzero(active)
    week_of = chains["weeks"][product, step]
    weeks = sorted(set(week_of))
    if not weeks:
        raise RuntimeError("Không có tuần đủ dữ liệu để chạy thực nghiệm 2.")
    by_week = {week: (product[week_of == week], step[week_of == week]) for week in weeks}

    rng = np.random.default_rng(42)
    reports = []
    calls = []
    pos_stock = {}

    class POSHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlparse(self.path)
            store = parse_qs(request.query).get("store", [""])[0]
            if request.path != "/stock" or store not in pos_stock:
                self.send_error(404)
                return
            payload = json.dumps(pos_stock[store]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), POSHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()

    try:
        for scenario in ("known_arrivals", "unplanned_arrivals"):
            # Trạng thái của từng chính sách: tồn thật, lần đếm trễ, hàng chia và số bán tuần trước.
            state = {
                policy: {name: np.full((n_products, n_stores), np.nan)
                         for name in ("actual", "count", "inflow", "sold")}
                for policy in POLICIES
            }
            for week_number, week in enumerate(weeks):
                rows, steps = by_week[week]
                products = codes[rows].tolist()
                starting = rows[steps == 0]
                q = q_all[rows, steps]
                demand = arrays["sales"][rows, steps]
                weekly_forecast = forecast[rows, steps]
                # Cùng một cú sốc hàng về cho mọi chính sách để so sánh ghép cặp.
                shock = np.zeros((len(rows), n_stores))
                if scenario == "unplanned_arrivals":
                    shock = SHOCK_QUANTITY * (rng.random(shock.shape) < SHOCK_RATE)

                for policy in POLICIES:
                    current = state[policy]
                    # Đa kỳ: chỉ chuỗi bắt đầu tuần này lấy tồn từ bảng mô phỏng.
                    # Đơn kỳ: mọi mã hàng lấy lại tồn từ bảng mô phỏng mỗi tuần.
                    if carry:
                        reset, reset_step = starting, np.zeros(len(starting), dtype=int)
                    else:
                        reset, reset_step = rows, steps
                    current["actual"][reset] = arrays["fresh_stock"][reset, reset_step]
                    current["count"][reset] = arrays["stale_stock"][reset, reset_step]
                    current["inflow"][reset] = arrays["known_arrivals"][reset, reset_step]
                    current["sold"][reset] = arrays["reported_sales"][reset, reset_step]
                    current["actual"][rows] += shock

                    actual = current["actual"][rows].astype(int)
                    stale_stock = current["count"][rows].astype(int)
                    estimated = (stale_stock + current["inflow"][rows]
                                 - current["sold"][rows]).astype(int)

                    # Tính điểm và chọn cửa hàng trước khi API công bố tồn hiện tại.
                    stale_allocation = allocate(weekly_forecast, stale_stock, q)
                    scores = []
                    for column in range(n_stores):
                        candidate = stale_stock.copy()
                        candidate[:, column] = estimated[:, column]
                        change = allocate(weekly_forecast, candidate, q) - stale_allocation
                        scores.append(int(np.abs(change).sum() // 2))
                    selected = {
                        "no_api": (),
                        "round_robin": (week_number % n_stores,),
                        "priority": (int(np.argmax(scores)),),
                        "full_sync": tuple(range(n_stores)),
                    }[policy]

                    # POS trả tồn thật của quỹ đạo thuộc chính sách đang xét.
                    pos_stock = {
                        str(store): dict(zip(products, actual[:, column].tolist()))
                        for column, store in enumerate(STORES)
                    }
                    stock_used = estimated.copy()
                    for column in selected:
                        store = STORES[column]
                        query = urlencode({"store": store})
                        url = f"http://127.0.0.1:{server.server_port}/stock?{query}"
                        with urlopen(url, timeout=5) as response:
                            snapshot = json.load(response)
                        stock_used[:, column] = [snapshot[product] for product in products]
                        calls.append((scenario, week, policy, store, *scores))

                    allocated = allocate(weekly_forecast, stock_used, q)
                    estimated_allocation = allocate(weekly_forecast, estimated, q)
                    available = actual + allocated
                    sold = np.minimum(available, demand)
                    changed = (allocated != estimated_allocation).any(axis=1)
                    reports.append(pd.DataFrame({
                        "scenario": scenario,
                        "target_week": week,
                        "external_code": products,
                        "chain_step": steps,
                        "policy": policy,
                        "shortage": (demand - sold).sum(axis=1),
                        "ending_stock": (available - sold).sum(axis=1),
                        "allocation_changed_vs_no_api": changed,
                    }))

                    # Nối sang tuần sau.
                    current["count"][rows] = actual
                    current["inflow"][rows] = allocated
                    current["sold"][rows] = sold
                    current["actual"][rows] = available - sold
    finally:
        server.shutdown()
        worker.join()
        server.server_close()

    details = pd.concat(reports, ignore_index=True)
    log = pd.DataFrame(calls, columns=[
        "scenario", "target_week", "policy", "retail",
        *[f"priority_score_{store}" for store in STORES],
    ])
    summary = details.groupby(["scenario", "policy"]).agg(
        shortage=("shortage", "sum"),
        ending_stock=("ending_stock", "sum"),
        changed_rate=("allocation_changed_vs_no_api", "mean"),
    )
    counts = log.groupby(["scenario", "policy"]).size()
    summary["api_calls"] = counts.reindex(summary.index, fill_value=0)
    for scenario, result in summary.groupby(level="scenario"):
        result = result.droplevel("scenario")
        budget = result.loc[list(POLICIES), "api_calls"]
        if budget.tolist() != [0, len(weeks), len(weeks), n_stores * len(weeks)]:
            raise RuntimeError(f"Ngân sách API không đúng trong {scenario}.")
        delta = result.loc["round_robin", "shortage"] - result.loc["priority", "shortage"]
        if scenario == "known_arrivals" and result["shortage"].nunique() != 1:
            raise RuntimeError("Các phương án phải trùng kết quả khi tồn ước tính bằng tồn mới.")
        print(f"{scenario}: luân phiên trừ ưu tiên = {delta:+.0f} đơn vị thiếu")

    details.to_csv(FOLDER / f"experiment_2{suffix}_pilot.csv", index=False)
    log.to_csv(FOLDER / f"experiment_2{suffix}_api_calls_pilot.csv", index=False)
    summary.to_csv(FOLDER / f"experiment_2{suffix}_summary_pilot.csv")
    print(summary.to_string())
    print(f"Đã lưu ba file kết quả thực nghiệm 2 ({mode}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=allocation_model.MODES, default="multi")
    run(parser.parse_args().mode)
