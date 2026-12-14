# Kết hợp: đa kỳ (chính) + đơn kỳ (phụ)

Câu hỏi nghiên cứu: khi chia một lượng hàng có hạn cho các cửa hàng, nâng cấp dự báo
(M0 → M1) hay cập nhật tồn kho kịp thời giúp giảm thiếu hàng nhiều hơn?

## Hai chế độ, một bộ code

| Chế độ | Tham số | Vai trò | Tồn đầu tuần |
|---|---|---|---|
| Đa kỳ | `--mode multi` (mặc định) | **Kết quả chính**: hệ thống chạy liên tục trong mùa | Tuần đầu lấy từ bảng mô phỏng; các tuần sau = tồn cuối tuần trước của chính phương án |
| Đơn kỳ | `--mode single` | **Phụ**: kiểm tra cài đặt, tách hiệu ứng từng quyết định | Mỗi tuần lấy lại từ bảng mô phỏng |

Cả hai dùng chung hàm `simulate` trong `04_experiment_allocation.py`; chỉ khác tham số `carry`.
File kết quả của đơn kỳ có hậu tố `_single` (ví dụ `experiment_1_single_pilot.csv`).

## Chạy

```powershell
$env:PYTHONUTF8 = 1
.venv\Scripts\python.exe run_all.py            # toàn bộ, khoảng 10-15 phút
.venv\Scripts\python.exe run_all.py --skip-lag # bỏ file 10
```

Chạy lẻ: `.venv\Scripts\python.exe 04_experiment_allocation.py --cluster pilot --mode single`

## Các file

| File | Việc |
|---|---|
| 01-03, 11 | Chuẩn bị dữ liệu, dự báo M0/M1, chọn cụm (giống bản gốc, không cần chạy lại) |
| 04 | Thực nghiệm 1: M0/M1 × tồn mới/chậm (+ độ nhạy `stale_plus_shipped`) |
| 05 | Bootstrap cho 04 |
| 06, 07 | Thực nghiệm 2: chính sách hỏi tồn qua API (chỉ pilot) và bootstrap |
| 08, 09 | Lưới λ × μ × mức cung, bootstrap và bản đồ nhiệt |
| 10 | Độ trễ tồn 0, 1, 2 tuần |
| **12** | **So sánh hai chế độ**: kiểm tra cài đặt + phân tách đa kỳ = đơn kỳ + phần tích lũy |
| run_all.py | Chạy tất cả theo đúng thứ tự |

Kết quả so sánh: `data/processed/comparison_single_multi.csv`, `data/processed/comparison_checks.csv`.

## Giả định chính của đa kỳ

- Tồn ban đầu từ mô phỏng (4 cái, +2 ở tuần 2, 4, 6, 8, 10); trong chuỗi chỉ Q bổ sung.
- Khách không mua được thì mất (không chờ hàng); không chuyển hàng giữa cửa hàng.
- Cách A: dự báo và Q tính từ số bán thật, không bị ảnh hưởng bởi thiếu hàng mô phỏng.
- Tồn chậm = tồn đếm được đầu tuần trước, chưa cộng hàng vừa gửi; `stale_plus_shipped`
  là phương án độ nhạy khi doanh nghiệp đã biết hàng mình vừa gửi.
