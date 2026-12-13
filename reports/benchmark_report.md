# Báo Cáo Benchmark Hiệu Năng: Pandas vs. PySpark (`100K / 1M / 5M` dòng)

## 1. Cấu hình môi trường & Quy trình kiểm soát đo lường

| Thông số | Giá trị thực đo |
| :--- | :--- |
| **Hệ điều hành** | `Windows-10-10.0.26300-SP0` |
| **CPU** | `14` nhân vật lý / `20` luồng logic (`Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`) |
| **Tổng RAM hệ thống** | `23.69 GB` *(khả dụng trước khi chạy: `8.5 GB`)* |
| **Phiên bản thư viện** | `Python 3.10.11` · `pyspark 3.5.10` · `pandas 2.3.3` · `pyarrow 25.0.1` · `vaderSentiment 3.3.2` · `psutil 7.2.2` |
| **Cấu hình Spark** | `master=local[*]`, `spark.driver.memory=4g`, `spark.sql.shuffle.partitions=20` |
| **Trạng thái Cache** | **DISABLED (no .cache()/.persist(); isolated subprocess reads fresh from Parquet on disk each run)** |
| **Phương pháp đo RAM** | `psutil` lấy mẫu chu kỳ `0.05s`, cộng gộp **RSS tiến trình cha + toàn bộ tiến trình con đệ quy** (bao gồm JVM và Python workers của PySpark) |
| **Tác vụ End-to-End đồng nhất** | Đọc Parquet mới từ đĩa → Inner Join `comments` × `videos` theo `video_id` → Tuned VADER bất đối xứng (`+0.40 / -0.25` + `YOUTUBE_CUSTOM_LEXICON`) → GroupBy `category_name` tính 6 KPI → ép thực thi hoàn tất (materialization) |

### Quy mô bộ dữ liệu tổng hợp có kiểm soát *(tách biệt hoàn toàn khỏi thời gian đo)*
| Quy mô | Số dòng Comments | Số Video duy nhất (sau gắn hậu tố `_b{i}`) | Số lô nhân bản | Số file Parquet Comments | Dung lượng đĩa (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **100K** | 100,000 | 2,364 | 1 | 8 | 6.24 MB |
| **1M** | 1,000,000 | 4,728 | 2 | 16 | 59.71 MB |
| **5M** | 5,000,000 | 18,912 | 8 | 20 | 296.12 MB |

> **Bảo toàn khóa Join:** Mỗi lô nhân bản đều gắn hậu tố `_b0, _b1, ...` đồng bộ lên `video_id` ở **cả 2 bảng** `comments` và `videos`, bảo toàn cấu trúc Join `1:N` nguyên bản và ngăn chặn hoàn toàn hiện tượng nổ tích Đề-các (Cartesian explosion). Dữ liệu tạm trong `data/benchmark_tmp/` được xóa sạch sau khi hoàn tất báo cáo; tuyệt đối không dùng dữ liệu nhân bản để tính Insight kinh doanh.

---

## 2. Bảng tổng hợp kết quả Benchmark (`Mean ± Std`, 3 lần lặp cô lập)

| Quy mô | Pandas Time (Mean ± Std) | PySpark Time (Mean ± Std) | Speedup (Pandas / PySpark) | Pandas Peak RAM (MB) | PySpark Peak RAM (MB) | Trạng thái |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100K** (100,000) | 9.53s ± 0.11s | 16.06s ± 0.43s | Pandas nhanh hơn 1.69× | 146.8 ± 3.1 | 1,042.0 ± 31.8 | OK (3/3 runs) |
| **1M** (1,000,000) | 98.76s ± 2.46s | 38.10s ± 1.62s | **PySpark nhanh hơn 2.59×** | 539.9 ± 12.4 | 2,404.3 ± 21.2 | OK (3/3 runs) |
| **5M** (5,000,000) | 594.91s ± 142.68s *(2 runs)* | 154.28s ± 12.11s *(3 runs)* | **PySpark nhanh hơn 3.86×** | 1,908.5 ± 11.8 | 3,764.3 ± 176.4 | Pandas: 2/3 (Run 3 dừng thủ công) · PySpark: 3/3 OK |

### Biểu đồ trực quan
- **Execution Time:** `reports/benchmark_execution_time.png`
- **Peak RAM (Process-Tree RSS):** `reports/benchmark_peak_ram.png`

---

## 3. Đối chiếu khớp kết quả đầu ra (Output Parity Check)

So sánh trực tiếp toàn bộ 6 cột KPI đầu ra (`total_comments`, `positive_rate`, `neutral_rate`, `negative_rate`, `avg_sentiment_score`, `avg_engagement_rate`) theo từng `category_name` giữa Pandas và PySpark với ngưỡng sai số tuyệt đối `< 1e-5`:

| Quy mô | Trạng thái Parity (`< 1e-5`) | Sai số tuyệt đối lớn nhất (`max_abs_diff`) | Số danh mục / dòng khớp |
| :---: | :---: | :---: | :---: |
| **100K** | **PASSED** | `0.00e+00` | 16 categories / 100,000 rows |
| **1M** | **PASSED** | `0.00e+00` | 16 categories / 1,000,000 rows |
| **5M** | **PASSED** | `0.00e+00` | 16 categories / 5,000,000 rows |

---

## 4. Bảng chi tiết toàn bộ 3 lần chạy (`Run 1 / Run 2 / Run 3`)

*(Ghi chú: `Execution Time` của PySpark tính trọn từ lúc khởi tạo `SparkSession` đến khi materialize kết quả cuối; `Compute Time` là thời gian tính toán thuần sau khi JVM đã sẵn sàng.)*

| Quy mô | Engine | Run | Trạng thái | Execution Time (s) | Compute Time (s) | Peak RAM RSS (MB) | Tổng dòng đầu ra |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100K | pandas | 1 | OK | 9.61 | 9.61 | 143.5 | 100,000 |
| 100K | pandas | 2 | OK | 9.41 | 9.41 | 147.5 | 100,000 |
| 100K | pandas | 3 | OK | 9.59 | 9.59 | 149.5 | 100,000 |
| 100K | pyspark | 1 | OK | 15.67 | 11.58 | 1,063.6 | 100,000 |
| 100K | pyspark | 2 | OK | 16.53 | 12.35 | 1,056.9 | 100,000 |
| 100K | pyspark | 3 | OK | 16.00 | 11.75 | 1,005.6 | 100,000 |
| 1M | pandas | 1 | OK | 99.85 | 99.85 | 547.1 | 1,000,000 |
| 1M | pandas | 2 | OK | 100.48 | 100.48 | 525.6 | 1,000,000 |
| 1M | pandas | 3 | OK | 95.94 | 95.94 | 547.0 | 1,000,000 |
| 1M | pyspark | 1 | OK | 38.88 | 34.94 | 2,406.1 | 1,000,000 |
| 1M | pyspark | 2 | OK | 36.25 | 32.07 | 2,382.2 | 1,000,000 |
| 1M | pyspark | 3 | OK | 39.18 | 35.14 | 2,424.6 | 1,000,000 |
| 5M | pandas | 1 | OK | 494.02 | 494.02 | 1,916.8 | 5,000,000 |
| 5M | pandas | 2 | OK | 695.80 | 695.80 | 1,900.1 | 5,000,000 |
| 5M | pandas | 3 | SKIPPED (dừng thủ công) | N/A | N/A | N/A | N/A |
| 5M | pyspark | 1 | OK | 161.45 | 157.31 | 3,847.5 | 5,000,000 |
| 5M | pyspark | 2 | OK | 161.09 | 156.97 | 3,561.7 | 5,000,000 |
| 5M | pyspark | 3 | OK | 140.29 | 136.29 | 3,883.6 | 5,000,000 |

---

## 5. Phân tích điểm giao cắt (Crossover Point) & Khả năng mở rộng

- **Mốc `100K` (100,000 dòng):** Pandas (`9.53s`, RAM `147 MB`) nhanh hơn PySpark (`16.06s`, RAM `1,042 MB`) **1.69×** vì ở quy mô nhỏ, chi phí khởi tạo JVM + lập lịch task của Spark chiếm tỷ trọng đáng kể (thời gian tính toán thuần của Spark sau khi mở session chỉ `11.90s`).
- **Mốc `1M` (1,000,000 dòng):** PySpark (`38.10s`) vượt lên **nhanh hơn Pandas (`98.76s`) 2.59×** nhờ tận dụng song song đa nhân CPU; Peak RAM Pandas = `540 MB` vs. PySpark (gồm cả JVM + workers) = `2,404 MB`.
- **Mốc `5M` (5,000,000 dòng):** PySpark (`154.28s ± 12.11s`) vượt lên **nhanh hơn Pandas (`594.91s ± 142.68s`, 2 lần đo; Run 3 dừng thủ công theo yêu cầu) 3.86×** nhờ tận dụng song song đa nhân CPU; Peak RAM Pandas = `1,908.5 MB` vs. PySpark (gồm cả JVM + workers) = `3,764.3 MB`.
- **So sánh độ dốc tăng trưởng RAM (`100K → 5M`, dữ liệu tăng 50×):**
  - Peak RAM của **Pandas** tăng **13.0×** (`146.8 MB → 1,908.5 MB`, tăng gần tuyến tính theo dung lượng bảng trong bộ nhớ; chưa gặp OOM trên máy RAM 23.69 GB nhưng mất ~10 phút/lần).
  - Peak RAM tiến trình cha + con của **PySpark** cao hơn về giá trị tuyệt đối do chi phí nền của JVM và nhiều Python worker chạy song song (đổi RAM lấy tốc độ nhanh hơn 2.59×–3.86×), nhưng chỉ tăng **3.6×** (`1,042.0 MB → 3,764.3 MB`, tăng dưới tuyến tính nhờ xử lý theo từng sóng phân vùng).

### Kết luận kiến trúc cho bài toán thực tế
1. **Dữ liệu nhỏ (`≤ 100K` dòng):** Pandas lợi thế hơn nhờ không tốn chi phí khởi tạo JVM (~3–5 giây) và footprint RAM nền thấp.
2. **Điểm giao cắt (Crossover Point — nằm giữa `100K` và `1M` dòng):** Khi dữ liệu tăng lên ngưỡng hàng trăm nghìn đến `1M` dòng với tác vụ nặng CPU/text như VADER Sentiment + Join + GroupBy, lợi thế đa luồng của PySpark `local[*]` hoàn toàn bù đắp chi phí khởi tạo JVM và bỏ xa Pandas đơn luồng.
3. **Dữ liệu quy mô lớn (`5M` dòng):** PySpark mở rộng gần tuyến tính theo thời gian và kiểm soát Peak RAM ổn định nhờ cơ chế xử lý theo phân vùng (partitioned execution), trong khi Pandas phải nạp toàn bộ bảng và cấu trúc chuỗi Python vào RAM cùng lúc, dẫn đến thời gian kéo dài hoặc rủi ro tràn bộ nhớ (OOM).
