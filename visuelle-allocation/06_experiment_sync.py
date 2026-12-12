"""Thực nghiệm 2: so sánh các chính sách xác nhận tồn qua API POS cục bộ."""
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


def load_cases():
    keys = ["target_week", "external_code", "retail"]
    details = pd.read_csv(FOLDER / "experiment_1_pilot.csv", dtype=allocation_model.DTYPE)
    fields = ["forecast", "q", "reference_sales", "fresh_stock",
              "known_arrivals", "reported_sales"]
    if not set(fields).issubset(details.columns):
        raise SystemExit("Hãy chạy file 04 phiên bản mới để xuất nhật ký tồn.")
    m1 = details.loc[details["model"].eq("m1")]
    fresh = m1.loc[m1["stock_condition"].eq("fresh_stock")].set_index(keys)
    stale = m1.loc[m1["stock_condition"].eq("stale_stock")].set_index(keys)
    cases = fresh[fields].join(
        stale[["stock_used"]].rename(columns={"stock_used": "stale_stock"}),
        validate="one_to_one",
    ).reset_index()
    estimated = cases["stale_stock"] + cases["known_arrivals"] - cases["reported_sales"]
    invalid = estimated.ne(cases["fresh_stock"]) | cases["reported_sales"].lt(0)
    if invalid.any():
        print(cases.loc[invalid, keys + fields + ["stale_stock"]].head().to_string(index=False))
        raise RuntimeError(f"Có {invalid.sum()} dòng sai cân bằng tồn.")
    return cases


def run():
    cases = load_cases()
    weeks = list(cases.groupby("target_week", sort=True))
    if not weeks:
        raise RuntimeError("Không có tuần đủ dữ liệu để chạy thực nghiệm 2.")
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
            for week_number, (week, frame) in enumerate(weeks):
                wide = frame.pivot(index="external_code", columns="retail")
                fields = ["forecast", "q", "reference_sales", "fresh_stock",
                          "stale_stock", "known_arrivals", "reported_sales"]
                values = {
                    name: wide[name].loc[:, list(STORES)].to_numpy()
                    for name in fields
                }
                if not np.array_equal(values["q"][:, 0], values["q"][:, 1]):
                    raise RuntimeError(f"Q không nhất quán ở tuần {week}.")
                products = wide.index.tolist()
                q = values["q"][:, 0].astype(int)
                forecast = values["forecast"]
                stale_stock = values["stale_stock"].astype(int)
                estimated = (stale_stock + values["known_arrivals"]
                             - values["reported_sales"]).astype(int)
                              # Tính điểm và chọn cửa hàng trước khi API công bố tồn hiện tại.
                stale_allocation = allocate(forecast, stale_stock, q)
                scores = []
                for column in range(len(STORES)):
                    candidate = stale_stock.copy()
                    candidate[:, column] = estimated[:, column]
                    change = allocate(forecast, candidate, q) - stale_allocation
                    scores.append(int(np.abs(change).sum() // 2))
                priority = int(np.argmax(scores))
                rotation = week_number % len(STORES)
                policies = {
                    "no_api": (),
                    "round_robin": (rotation,),
                    "priority": (priority,),
                    "full_sync": (0, 1),
                }

                actual = values["fresh_stock"].astype(int)
                if scenario == "unplanned_arrivals":
                    shock = rng.random(actual.shape) < SHOCK_RATE
                    actual += SHOCK_QUANTITY * shock
                pos_stock = {
                    str(store): dict(zip(products, actual[:, column].tolist()))
                    for column, store in enumerate(STORES)
                }

                estimated_allocation = allocate(forecast, estimated, q)
                for policy, selected in policies.items():
                    stock_used = estimated.copy()
                    for column in selected:
                        store = STORES[column]
                        query = urlencode({"store": store})
                        url = f"http://127.0.0.1:{server.server_port}/stock?{query}"
                        with urlopen(url, timeout=5) as response:
                            snapshot = json.load(response)
                        stock_used[:, column] = [snapshot[product] for product in products]
                        calls.append((scenario, week, policy, store, *scores))

                    allocated = allocate(forecast, stock_used, q)
                    balance = actual + allocated - values["reference_sales"]
                    changed = (allocated != estimated_allocation).any(axis=1)
                    reports.append(pd.DataFrame({
                        "scenario": scenario,
                        "target_week": week,
                        "external_code": products,
                        "policy": policy,
                        "shortage": np.maximum(-balance, 0).sum(axis=1),
                        "ending_stock": np.maximum(balance, 0).sum(axis=1),
                        "allocation_changed_vs_no_api": changed,
                    }))
    finally:
        server.shutdown()
        worker.join()
        server.server_close()

    details = pd.concat(reports, ignore_index=True)
    log = pd.DataFrame(calls, columns=[
        "scenario", "target_week", "policy", "retail",
        "priority_score_12", "priority_score_30",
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
        budget = result.loc[["no_api", "round_robin", "priority", "full_sync"], "api_calls"]
        if budget.tolist() != [0, len(weeks), len(weeks), 2 * len(weeks)]:
            raise RuntimeError(f"Ngân sách API không đúng trong {scenario}.")
        delta = result.loc["round_robin", "shortage"] - result.loc["priority", "shortage"]
        if scenario == "known_arrivals" and result["shortage"].nunique() != 1:
            raise RuntimeError("Các phương án phải trùng kết quả khi tồn ước tính bằng tồn mới.")
        print(f"{scenario}: luân phiên trừ ưu tiên = {delta:+.0f} đơn vị thiếu")

    details.to_csv(FOLDER / "experiment_2_pilot.csv", index=False)
    log.to_csv(FOLDER / "experiment_2_api_calls_pilot.csv", index=False)
    summary.to_csv(FOLDER / "experiment_2_summary_pilot.csv")
    print(summary.to_string())
    print("Đã lưu ba file kết quả thực nghiệm 2.")


if __name__ == "__main__":
    run()
