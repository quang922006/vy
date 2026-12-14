"""Chạy toàn bộ thực nghiệm: đa kỳ (chính), đơn kỳ (phụ), rồi so sánh hai chế độ.

File 01-03 và 11 (chuẩn bị dữ liệu, dự báo, chọn cụm) không chạy lại ở đây vì kết
quả của chúng đã có trong data/processed và giống nhau cho cả hai chế độ.

Cách dùng:  .venv\\Scripts\\python.exe run_all.py
            .venv\\Scripts\\python.exe run_all.py --skip-lag   (bỏ file 10, chạy lâu nhất)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLUSTERS = ("pilot", "cluster_01", "cluster_02")
MODES = ("multi", "single")


def step(script, *args):
    command = [sys.executable, str(HERE / script), *args]
    print(f"\n>>> {script} {' '.join(args)}", flush=True)
    environment = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run(command, check=True, cwd=HERE, env=environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-lag", action="store_true", help="Bỏ qua file 10.")
    skip_lag = parser.parse_args().skip_lag
    for mode in MODES:
        for cluster in CLUSTERS:
            options = ("--cluster", cluster, "--mode", mode)
            step("04_experiment_allocation.py", *options)
            step("05_bootstrap_experiment_1.py", *options)
            step("08_grid_lambda_mu.py", *options)
            step("09_bootstrap_grid.py", *options)
            if not skip_lag:
                step("10_lag_experiment.py", *options)
        step("06_experiment_sync.py", "--mode", mode)
        step("07_bootstrap_experiment_2.py", "--mode", mode)
    step("12_compare_single_multi.py")


if __name__ == "__main__":
    main()
