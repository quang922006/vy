# Dự báo hay tồn kho kịp thời: cái nào giảm thiếu hàng nhiều hơn?

Bộ script thực nghiệm cho nghiên cứu về phân bổ hàng thời trang giữa nhiều cửa hàng,
dùng dữ liệu bán hàng công khai Visuelle 2.0.

Khi lượng hàng mỗi tuần không đủ chia cho mọi cửa hàng, chuỗi bán lẻ có thể giảm thiếu
hàng bằng hai cách:

- **Nâng cấp dự báo**: thay trung bình trượt 3 tuần (M0) bằng LightGBM (M1).
- **Cập nhật tồn kho kịp thời**: dùng tồn đúng thay cho tồn chậm 1–2 tuần (ví dụ qua API POS).

Dự án đo xem mỗi cách giảm được bao nhiêu đơn vị thiếu hàng, và hai cách có bổ trợ nhau không.

## Câu hỏi nghiên cứu

- **RQ1**: Khi tồn kho đúng, dự báo tốt hơn (M1) có giảm thiếu hàng so với M0 không?
- **RQ2**: Lợi ích của M1 có phụ thuộc vào độ mới của tồn kho không (tương tác)?
- **Phụ**: Cần nâng dự báo đến mức nào để bằng lợi ích của việc cập nhật tồn đầy đủ?
  Kết luận có giữ nguyên khi đổi mức cung, độ trễ tồn và cụm cửa hàng không?
- **Thực nghiệm 2**: Khi chỉ được gọi API tồn kho có hạn, nên hỏi cửa hàng nào trước?

## Cài đặt

Cần Python 3 và các thư viện:

```
pip install pandas numpy lightgbm matplotlib
```

Thư mục `.venv` đi kèm được tạo trên macOS, không dùng được trên Windows hoặc Linux.

Đặt file dữ liệu gốc tại `data/raw/sales.csv`. Mọi kết quả được ghi vào `data/processed/`.

## Thứ tự chạy

Các file được đánh số theo thứ tự chạy. File sau đọc kết quả của file trước.

```
# Cụm thử nghiệm (pilot: cửa hàng 12 và 30)
python 01_prepare_weekly.py
python 02_split_and_run_m0.py
python 03_train_lightgbm.py
python 04_experiment_allocation.py
python 05_bootstrap_experiment_1.py
python 06_experiment_sync.py
python 07_bootstrap_experiment_2.py
python 08_grid_lambda_mu.py
python 09_bootstrap_grid.py
python 10_lag_experiment.py

# Mở rộng sang các cụm khác
python 11_select_clusters.py
# Chạy lại 01–05 và 08–10 với --cluster cluster_01, sau đó --cluster cluster_02
```

Phụ thuộc giữa các file: `01 → 02 → 03 → 04`, sau đó `04 → 05, 06, 08, 10`; `06 → 07`; `08 → 09`.

Tham số `--cluster` nhận một trong ba giá trị:

| Cụm          | Cửa hàng         |
|--------------|------------------|
| `pilot`      | 12, 30           |
| `cluster_01` | 3, 12, 30, 36    |
| `cluster_02` | 18, 19, 46, 47   |

File 06 và 07 chỉ chạy cho `pilot`.

## Từng bước

### Giai đoạn 1: Chuẩn bị dữ liệu

- **`01_prepare_weekly.py`**: Chuyển dữ liệu gốc (12 cột số bán theo tuần) sang dạng
  mỗi dòng một tuần, tính `lag_1..3`. Một **ca** là một cặp (mã hàng, tuần) mà mọi cửa
  hàng trong cụm đều có số bán và đủ 3 tuần lịch sử.
  Đầu ra: `weekly_sales_{cluster}.csv`, `paired_weeks_{cluster}.csv`.
- **`02_split_and_run_m0.py`**: Chia train/test. Test gồm các tuần từ 2019-01-07. Train
  gồm các tuần kết thúc trước 2019-01-01 và loại các mã hàng đã có trong test. Tính dự
  báo M0 = trung bình 3 tuần gần nhất.
  Đầu ra: `train_{cluster}.csv`, `test_m0_{cluster}.csv`.

### Giai đoạn 2: Dự báo

- **`03_train_lightgbm.py`**: Huấn luyện M1 (LightGBM, hàm mục tiêu L1) trên 3 lag, tuổi
  sản phẩm, cửa hàng, nhóm hàng và mùa.
  Đầu ra: `test_m0_m1_{cluster}.csv`.

### Giai đoạn 3: Thực nghiệm 1

- **`04_experiment_allocation.py`**: File lõi. Các file 06, 08 và 10 nạp lại hàm của nó.
  - `simulate_stock`: mô phỏng tồn kho. Tồn đầu 4, hàng về +2 ở các tuần tuổi
    2, 4, 6, 8, 10, bán được = min(tồn sẵn có, số bán thực). Ghi lại tồn đúng
    (`fresh_stock`) và tồn chậm 1 tuần (`stale_stock`).
  - Lượng cung mỗi ca: `Q = ceil(0.75 × tổng trung bình 3 tuần của các cửa hàng)`.
  - `allocate`: tính `gap = max(dự báo − tồn, 0)`, chia cho cửa hàng có gap lớn nhất
    trước (tối đa `ceil(gap)` mỗi nơi), phần dư chia đều.
  - Chạy lưới 2×2 (M0/M1 × tồn đúng/tồn chậm). Thiếu hàng luôn được chấm bằng tồn đúng:
    `shortage = max(số bán thực − tồn đúng − lượng được chia, 0)`.
  - Đầu ra: `experiment_1_{cluster}.csv`, `experiment_1_summary_{cluster}.csv`.
- **`05_bootstrap_experiment_1.py`**: Khoảng tin cậy 95% bằng bootstrap 5000 lượt, lấy
  mẫu lại theo mã hàng.
  Đầu ra: `experiment_1_bootstrap_{cluster}.csv`.

### Giai đoạn 4: Thực nghiệm 2 (chỉ pilot)

- **`06_experiment_sync.py`**: Dựng một server HTTP cục bộ giả lập POS. So sánh 4 chính
  sách lấy tồn: `no_api`, `round_robin` (luân phiên 1 cửa hàng mỗi tuần), `priority`
  (hỏi cửa hàng mà việc cập nhật làm thay đổi phân bổ nhiều nhất), `full_sync`.
  Có 2 kịch bản: `known_arrivals` (tồn ước tính khớp tồn thật, dùng để tự kiểm tra) và
  `unplanned_arrivals` (mỗi ô có 20% khả năng nhận thêm 2 đơn vị ngoài kế hoạch).
- **`07_bootstrap_experiment_2.py`**: Khoảng tin cậy cho chênh lệch `round_robin − priority`.

### Giai đoạn 5: Mở rộng

- **`08_grid_lambda_mu.py`**: Lưới liều. λ trộn dự báo giữa M0 (λ = 0) và số bán thực
  (λ = 1). μ trộn tồn giữa tồn chậm (μ = 0) và tồn đúng (μ = 1). Chạy với mức cung
  50%, 75%, 100%. Bốn góc của lưới phải khớp với kết quả file 04.
- **`09_bootstrap_grid.py`**: Bootstrap trên lưới của file 08, kèm heatmap. Chỉ số chính:
  `gain`, `interaction`, `lambda_equivalent_to_full_stock_update`.
- **`10_lag_experiment.py`**: Lặp lại lưới λ × μ với độ trễ tồn 0, 1, 2 tuần. Độ trễ 0
  là nhóm đối chứng.
- **`11_select_clusters.py`**: Chọn cụm 4 cửa hàng chỉ dựa trên độ phủ dữ liệu, không
  dùng kết quả thực nghiệm. Ngưỡng tối thiểu 2000 ca test được đặt trước khi chạy.
  Về logic, đây là bước đầu của giai đoạn mở rộng.

## Đọc kết quả bootstrap (file 05)

Đơn vị là tổng số đơn vị thiếu hàng trên tập test. Số dương nghĩa là thiếu hàng giảm.
Ký hiệu S(dự báo, tồn) là tổng thiếu hàng của phương án đó.

| Chỉ số                  | Công thức                                | Ý nghĩa                                          |
|-------------------------|------------------------------------------|--------------------------------------------------|
| `rq1_m1_benefit_fresh`  | S(M0, đúng) − S(M1, đúng)                | Lợi ích của M1 khi tồn đúng (RQ1)                |
| `m1_benefit_stale`      | S(M0, chậm) − S(M1, chậm)                | Lợi ích của M1 khi tồn chậm                      |
| `rq2_fresh_minus_stale` | hiệu hai dòng trên                       | Tương tác giữa dự báo và độ mới của tồn (RQ2)    |
| `gap_forecast_vs_stock` | S(M0, đúng) − S(M1, chậm)                | Chỉ nâng dự báo trừ chỉ cập nhật tồn             |

Khoảng tin cậy 95% không chứa 0 thì hiệu ứng có ý nghĩa thống kê. Khoảng chứa 0 thì
chưa kết luận được, không có nghĩa là đã chứng minh hiệu ứng bằng 0.

## Giới hạn

- Tồn kho được mô phỏng, không phải dữ liệu thật.
- Quy mô nhỏ: mỗi cụm 2–4 cửa hàng.
- Quy tắc phân bổ là một luật ưu tiên đơn giản, không phải bài toán tối ưu, và chưa có
  ràng buộc thực tế như số lượng tối thiểu mỗi lần giao, kích cỡ, chi phí vận chuyển.
- Các con số cụ thể chỉ đúng trong điều kiện thực nghiệm. Thứ chuyển giao được là xu
  hướng và phương pháp đánh giá.
