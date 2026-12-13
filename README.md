# YouTube Social Media Analytics — End-to-End Big Data Portfolio (PySpark `local[*]`)

> **Tóm tắt dự án:** Xây dựng hệ thống **End-to-End Big Data Analytics & Executive BI** trên dữ liệu mạng xã hội YouTube (`USvideos.csv`, `UScomments.csv`, `US_category_id.json` — Kaggle *datasnaek*) theo kiến trúc tinh gọn trên **PySpark `local[*]`**, tích hợp **Single Validation Gatekeeper 3 tầng**, **Process-Verified Atomic Lock**, **Zero-Downtime Staging-to-Production Publish (MongoDB Atlas)**, **Tuned VADER NLP**, **Benchmark Pandas vs. PySpark (`100K / 1M / 5M`)**, **Watchdog tự động**, **Streamlit Executive BI (Plotly)** và bộ kiểm thử tự động **TC01–TC12**.
>
> *Lưu ý phạm vi môi trường:* Dự án vận hành hoàn toàn trên máy cục bộ ở chế độ `local[*]` (không giả lập distributed cluster, không phát sinh hạ tầng nặng như Docker, Airflow, Kafka hay Hadoop cluster).

---

## 1. Kiến trúc Hệ thống & Cấu trúc dự án

```mermaid
flowchart LR
    T["3 Điểm Kích Hoạt<br/>CLI run_pipeline.py<br/>Watchdog watch_raw.py (5s)<br/>Streamlit Upload (app.py)"] --> L["Atomic Lock (.pipeline.lock)<br/>O_CREAT|O_EXCL + psutil PID<br/>& Single Gatekeeper<br/>validate_input_bundle()"]
    L --> S["Staging Workspace (1 SparkSession)<br/>01 Ingestion -> 02 Cleaning/Dedup<br/>-> 03 Broadcast Join + Tuned VADER"]
    S --> P["Processed Parquet (Snappy)<br/>72.29 MB -> 41.83 MB (-42.13%)<br/>& 4 Aggregated JSONs (2,398 docs)"]
    P --> E["04: Controlled Benchmark<br/>100K / 1M / 5M rows<br/>Pandas vs. PySpark · Parity 0.00e+00"]
    P --> M["05: Zero-Downtime MongoDB Atlas<br/>*_staging_<run_id> -> Verify 100%<br/>renameCollection + active_release"]
    M --> W["Streamlit Executive BI (app.py)<br/>Dark SaaS · Plotly · 4 Tabs<br/>Auto JSON Fallback when Offline"]
    P --> H["Notebooks & Figures<br/>Bootstrap CI · Stratification<br/>7 Analytical Charts (300 DPI)"]
```

### Tech Stack tinh gọn
- **Big Data & Data Processing:** `pyspark` (`3.5.10`, `local[*]`), `pandas` (`2.3.3`)
- **NLP Sentiment:** `vaderSentiment` (`3.3.2`) — tinh chỉnh ngưỡng bất đối xứng & Custom YouTube Lexicon *(kiểm chứng sơ bộ trên Dev-50 & Validation-100 đối chiếu RoBERTa, Exact McNemar `p = 0.6291`)*
- **Database Serving:** `pymongo` (`4.18.3`), `python-dotenv` (`MongoDB Atlas` + `active_release` zero-downtime swap)
- **Benchmark & Visualization:** `psutil`, `matplotlib`, `seaborn`, `jupyter`
- **Automation, Executive Web App & Testing:** `streamlit` (`1.65.0`), `plotly` (`7.2.0`), `watchdog` (`6.0.0`), `pytest` (`9.2.0`)

### Cấu trúc thư mục
```text
├── .streamlit/
│   └── config.toml                      # Dark Executive BI Theme + maxUploadSize = 500 MB
├── config/
│   └── config.py                        # Đường dẫn, SparkSession local[*], ngưỡng Validation & Tuned VADER
├── utils/
│   └── lock_manager.py                  # Process-Verified Atomic Lock (.pipeline.lock qua O_CREAT|O_EXCL + psutil)
├── data/                                # Bị bỏ qua bởi .gitignore
│   ├── raw/                             # Bộ 3 file active: USvideos.csv, UScomments.csv, US_category_id.json
│   ├── processed/                       # videos_clean.parquet, comments_clean.parquet
│   ├── aggregated/                      # 4 file JSON tổng hợp gọn cho Viz, Web App & MongoDB
│   ├── staging/                         # Khu vực xử lý cô lập theo <run_id> (tự dọn sau publish/rollback)
│   └── backup/                          # Tự động sao lưu data/raw/ cũ trước mỗi lần publish
├── src/
│   ├── 01_data_ingestion.py             # Single Gatekeeper validate_input_bundle() + PySpark raw loaders
│   ├── 02_data_cleaning.py              # Ánh xạ category, khử trùng video_id, làm sạch text & xuất Parquet
│   ├── 03_analytics_nlp.py              # Broadcast Join, ER & Dislike Ratio, Tuned VADER UDF (+ cờ --audit)
│   ├── 04_benchmark.py                  # Nhân bản đồng bộ 100K/1M/5M, benchmark cô lập Pandas vs. PySpark
│   ├── 05_mongodb_serving.py            # Zero-downtime MongoDB staging -> renameCollection + active_release
│   ├── prepare_100_new_sample.py        # Tạo tập Validation 100 mẫu mới không trùng tập Dev
│   └── test_sentiment_improvement.py    # Script tái lập thực nghiệm VADER vs. DistilBERT vs. RoBERTa (PyTorch)
├── tests/
│   └── test_input_bundle_validation.py  # Bộ kiểm thử tự động Unit / Integration / Concurrency (TC01–TC12)
├── notebooks/
│   ├── 01_data_exploration.ipynb        # Khám phá dữ liệu thô & sạch (EDA)
│   └── 02_visualization.ipynb           # Kiểm định thống kê (CI, Confounding) & xuất 7 biểu đồ PNG
├── reports/
│   ├── figures/                         # 7 biểu đồ phân tích & kiểm định (300 DPI)
│   ├── benchmark/                       # benchmark_results.csv / .json
│   ├── benchmark_report.md              # Báo cáo chi tiết Benchmark Pandas vs. PySpark
│   ├── sentiment_method_selection.md    # Báo cáo đánh giá Dev-50 & Validation-100 chọn phương pháp NLP
│   ├── test_execution_report.md         # Báo cáo kết quả thực thi thực tế TC01–TC12 & live pipeline
│   └── marketing_query_results.json     # Đầu ra tường minh 2 truy vấn Marketing trên MongoDB
├── run_pipeline.py                      # End-to-End Orchestrator (1 SparkSession + Atomic Publish + Rollback)
├── watch_raw.py                         # Watchdog daemon theo dõi data/raw/ (debounce 5s + Validation Gate)
├── app.py                               # Streamlit Executive BI (Dark SaaS · Plotly · 4 Tabs + 3-File Upload Gate)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 2. Kết quả Kỹ thuật nổi bật (Data Engineering & NLP)

### 2.1. Chất lượng dữ liệu & Tối ưu lưu trữ Parquet (`01` & `02`)
- **Khớp khóa Join `video_id` & kiểm tra chất lượng parse:** Đọc `UScomments.csv` với `multiLine=True` và `escape='"'` đạt **100.00% khóa `video_id` khớp** (`691,407 / 691,407` dòng) với bảng Videos *(lưu ý: khớp khóa không đồng nghĩa 100% bản ghi sạch — kiểm tra kiểu dữ liệu vẫn phát hiện và loại `2,633` dòng null/malformed/rỗng ở Bước 2, bao gồm `6` dòng `likes` và `5` dòng `replies` chứa chữ)*. Trong `2,364` video duy nhất, có **`2,266` video (`95.85%`)** có bình luận và **`98` video (`4.15%`)** không có bình luận nào (nên `category_kpis.json` tính trên `2,364` video, còn `sentiment_vs_engagement.json` tính trên `2,266` video có bình luận).
- **Khử trùng lặp trước Join:** `USvideos.csv` có tới **70.44% dòng trùng `video_id`** (`5,634 / 7,998` bản ghi nhiều ngày trending). Giữ bản ghi mới nhất theo `(trending_date, views, likes)` thu về đúng **2,364 video duy nhất** (`2017-09-13` → `2017-10-22`, `0` Unknown category).
- **Làm sạch bình luận bằng Spark built-ins** (`lower`, `trim`, `regexp_replace`): `691,407` → **688,774 bình luận sạch** (loại `2,633` dòng null/malformed/rỗng).

| Dataset | Raw CSV (MB) | Clean Parquet Snappy (MB) | Giảm dung lượng (%) |
| :--- | :---: | :---: | :---: |
| `USvideos` | 2.84 | 0.53 | **-81.23%** |
| `UScomments` | 69.44 | 41.30 | **-40.53%** |
| **Tổng cộng** | **72.29** | **41.83** | **-42.13%** |

### 2.2. Kiểm chứng sơ bộ & Lựa chọn phương pháp Cảm xúc (`03` & [Báo cáo NLP](reports/sentiment_method_selection.md))
Thay vì dùng mặc định VADER (`±0.05`) một cách mù quáng, dự án thực hiện kiểm chứng định hướng sơ bộ trên **tập Dev (`n = 50`)** và **tập Validation dùng để chọn mô hình (`n = 100`, độc lập với Dev, mẫu ngẫu nhiên không hoàn lại gồm `97` video khác nhau thuộc `14/16` danh mục; cố định threshold/lexicon trước khi chạy, nhưng chưa có tập Test thứ 3 tách riêng)**:

| Phương pháp (Tập Validation sơ bộ, `n = 100`) | Accuracy (Wilson 95% CI) | Macro F1 | Neutral Recall | Thời gian (100 dòng) | Quyết định |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `vaderSentiment` Baseline (`±0.05`) | 61.0% | 0.6049 | 48.7% | `0.0119s` | Baseline |
| Tuned VADER đối xứng (`±0.25` + Custom Lexicon) | 64.0% | 0.6353 | 61.5% | `0.0116s` | Tốt hơn Baseline |
| **Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon)** | **66.0% `[56.3%, 74.5%]`** | **0.6532** | **69.2%** | **`0.0116s`** | **Lựa chọn chính (`03_analytics_nlp.py`)** |
| DistilBERT Multilingual (`lxyuan/distilbert-multilingual`, CPU) | 52.0% | 0.4542 | 7.7% | `4.5643s` | Loại (mất lớp Neutral) |
| Cascading VADER + RoBERTa (`[-0.35, +0.45]`, CPU) | **69.0% `[59.4%, 77.2%]`** | **0.6801** | 51.3% | `2.2024s` | Tùy chọn kiểm toán (`--audit`) — McNemar `p = 0.6291` (n.s.) |

- **Kiểm định cặp Exact McNemar (`Cascading` vs. `Tuned VADER`):** Mức tăng `+3` điểm phần trăm (`b = 10` câu cứu được, `c = 7` câu sai ngược) cho **`p = 0.6291`** — **chưa có ý nghĩa thống kê**, trong khi chi phí CPU cao hơn **~190 lần** trên benchmark cục bộ → giữ **Tuned VADER** làm pipeline chính.
- **Thực thi trọn bộ `688,774` bình luận sạch trên PySpark `local[*]`:** Hoàn tất trong **53.50 giây** (Broadcast Join + worker-level singleton UDF), cho phân bố cảm xúc **Neutral 42.66%**, **Positive 39.78%**, **Negative 17.56%**.

### 2.3. Benchmark hiệu năng Pandas vs. PySpark (`04` & [Báo cáo Benchmark](reports/benchmark_report.md))
Đo trên tiến trình con cô lập (`subprocess`), tắt cache, đọc Parquet mới mỗi lần, tác vụ end-to-end đồng nhất (`Read Parquet → Join → Tuned VADER → GroupBy 6 KPI`) trên máy `14P / 20L CPU`, `23.69 GB RAM`:

| Quy mô | Pandas Time (`Mean ± Std`) | PySpark Time (`Mean ± Std`) | Speedup | Pandas Peak RAM (MB) | PySpark Peak RAM (MB)* | Output Parity (`< 1e-5`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100K** | `9.53s ± 0.11s` *(3 runs)* | `16.06s ± 0.43s` *(3 runs)* | Pandas nhanh hơn `1.69×` | `146.8 ± 3.1` | `1,042.0 ± 31.8` | **PASSED (`0.00e+00`)** |
| **1M** | `98.76s ± 2.46s` *(3 runs)* | **`38.10s ± 1.62s`** *(3 runs)* | **PySpark nhanh hơn `2.59×`** | `539.9 ± 12.4` | `2,404.3 ± 21.2` | **PASSED (`0.00e+00`)** |
| **5M** | `594.91s ± 142.68s` *(2 runs)* | **`154.28s ± 12.11s`** *(3 runs)* | **PySpark nhanh hơn `3.86×`** | `1,908.5 ± 11.8` | `3,764.3 ± 176.4` | **PASSED (`0.00e+00`)** |

*\*Peak RAM PySpark đo cộng gộp RSS tiến trình cha + toàn bộ tiến trình con (JVM + Python workers) qua `psutil` chu kỳ `0.05s`. Trên **3 mốc thử nghiệm `100K → 5M`** (dữ liệu tăng `50×`), Peak RAM quan sát được của Pandas tăng `13.0×` còn của PySpark tăng `3.6×` (lưu ý: 3 điểm đo chỉ phản ánh hành vi thực nghiệm trong phạm vi test, chưa đủ kết luận độ phức tạp bộ nhớ tiệm cận).*

![Benchmark Execution Time](reports/benchmark_execution_time.png)
![Benchmark Peak RAM](reports/benchmark_peak_ram.png)

### 2.4. Tự động hóa Pipeline, Validation Gate, Executive BI Web App & Kiểm thử (`TC01–TC12`)
- **Single Gatekeeper Validation (`src/01_data_ingestion.py::validate_input_bundle`):** Toàn bộ 3 điểm kích hoạt (CLI `run_pipeline.py`, Watchdog `watch_raw.py`, Streamlit Upload `app.py`) dùng chung duy nhất 1 cổng kiểm tra 3 tầng thuần Python (không khởi động PySpark):
  - *Layer 1 (Integrity & Stability):* Kiểm tra đủ 3 file, `> 0 bytes`, polling kích thước (`2` nhịp × `1.0s`) trả `INCOMPLETE` / `WAITING` / `INVALID` và tính SHA-256 `bundle_fingerprint`.
  - *Layer 2 (Streaming CSV/JSON Schema):* Parse streaming `utf-8-sig` (NUL-safe, không nạp 70 MB vào RAM), kiểm tra schema bắt buộc và tỷ lệ numeric validity từng cột (`>= 99%`, cảnh báo nếu có vài dòng lỗi lẻ).
  - *Layer 3 (Cross-file Consistency):* Kiểm tra distinct `video_id` overlap (`>= 80%`), chênh lệch `mtime` (`> 600s` cảnh báo/chặn theo policy) và đối chiếu `category_id`. Chạy trên bộ dữ liệu thật 72 MB: **`VALID` trong `12.40s` (`100.0%` overlap)**.
- **Process-Verified Atomic Lock & Staging-to-Production Publish:**
  - `utils/lock_manager.py` khóa `.pipeline.lock` nguyên tử cấp OS (`O_CREAT | O_EXCL`) kèm xác minh PID sống qua `psutil.pid_exists()` và tự thu hồi stale lock.
  - `run_pipeline.py` chạy toàn bộ Steps `01 → 02 → 03` chung **1 `SparkSession`** trong `data/staging/<run_id>/`, đẩy MongoDB Atlas vào staging collections (`*_staging_<run_id>`) → verify 100% số document & chạy trước 2 Marketing Pipelines → promote nguyên tử bằng **`renameCollection(..., dropTarget=True)`** + cập nhật con trỏ **`active_release`** → backup `data/raw/` sang `data/backup/<run_id>/` → publish & ghi `.last_processed_manifest.json` (chạy thực tế trọn bộ 688K dòng thành công trong **`204.04s`**; tự động rollback sạch nếu bất kỳ bước nào lỗi).
- **Executive BI Streamlit App (`app.py` + `.streamlit/config.toml`):** Giao diện Dark SaaS (`#0E1117` / `#161B22` / `#00D4AA` / `#FF4B4B`), đọc từ MongoDB Atlas `active_release` kèm **Offline JSON Fallback** tự động, 4 thẻ Executive KPI đồng nhất mẫu `n = 2,364` (`Median ER 3.09%`, `Median DR 2.87%`), 4 tab biểu đồ **Plotly tương tác** (Weighted vs. Median ER, 100% Sentiment Stacked, Bubble Chart Influencer Pipeline 1, Scatter & Priority Cards Pipeline 2, Video Explorer kèm `LinkColumn` & `ProgressColumn`) và **Upload Gate 3 file** thu gọn trong Sidebar (`maxUploadSize = 500 MB`, `st.status()`).
- **Kiểm thử thực tế ([Báo cáo kiểm thử TC01–TC12](reports/test_execution_report.md)):** Chạy thật `pytest 9.2.0` trên `tests/test_input_bundle_validation.py` → **`13 / 13 PASSED` trong `60.52s`** (9 Unit tests TC01–TC09, 2 Integration Rollback tests TC10–TC11, 2 Multi-process Atomic Lock & Stale-PID Concurrency tests TC12 & TC12b) + **`CLEAN APPTEST PASS`** (`0` exception, `0` warning) + **`HTTP 200 ok`** trên `/_stcore/health`.

---

## 3. Phân tích Hiệu suất Nội dung Tự nhiên & Gợi ý Sàng lọc cho Marketing

> **Phạm vi dữ liệu & cách diễn giải:** Toàn bộ phân tích dưới đây dựa trên dữ liệu **YouTube US Organic Trending trong cửa sổ 40 ngày (`2017-09-13` → `2017-10-22`, `2,364` video duy nhất, `688,774` bình luận sạch)**. Kết quả phục vụ **đánh giá hiệu suất nội dung tự nhiên (Organic Content Performance) và sàng lọc danh sách sơ bộ (Preliminary Screening)** — **không** thay thế dữ liệu quảng cáo trả phí (`CPM / CPC / CTR / ROAS`), bảng giá Influencer hay kiểm toán lịch sử toàn kênh.

### 3.1. Hiệu suất, Phân phối Views & Độ bền chỉ số theo Danh mục
![Category Performance](reports/figures/01_category_performance.png)
![Sentiment by Category](reports/figures/02_sentiment_by_category.png)

Để tránh sai lệch do công thức gộp (`Unweighted Mean ER` bị kéo bởi video ít lượt xem) và phân phối lượt xem lệch phải (`right-skewed` bị kéo bởi vài video ngoại lai), `03_analytics_nlp.py` tính song song cả **Mean / Median / View-Weighted ER** và **Mean / Median / P90 Views** (`data/aggregated/category_kpis.json`):

| Danh mục (Top 10 theo số video, `n >= 94`) | Số video (`n`) | Avg ER (%) | Median ER (%) | Weighted ER (%)* | Avg Views | Median Views | P90 Views | Avg DR (%) | Weighted DR (%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Howto & Style** | 262 | **5.42%** | **5.08%** | **5.84%** | 556K | 247K | 1.35M | 2.86% | **2.31%** |
| **Music** | 335 | 5.11% | 4.70% | 5.15% | **1.44M** | 255K | 3.03M | **2.68%** | 3.09% |
| **Comedy** | 214 | 4.70% | 3.76% | 4.65% | 1.32M | **804K** | **3.16M** | 5.62% | 3.38% |
| **People & Blogs** | 256 | 3.85% | 3.36% | 4.13% | 893K | 241K | 2.58M | 9.47% | 7.52% |
| **Education** | 94 | 3.67% | 3.65% | 3.41% | 551K | 252K | 1.96M | 5.49% | 4.58% |
| **Film & Animation** | 101 | 3.08% | 2.29% | 2.58% | 967K | 317K | 2.35M | 5.86% | 4.67% |
| **Science & Technology** | 151 | 3.00% | 2.72% | 2.67% | 862K | 312K | 2.22M | 5.89% | 6.84% |
| **Entertainment** | 477 | 2.97% | 2.15% | 3.06% | 1.06M | 383K | 2.15M | 7.57% | 5.84% |
| **Sports** | 149 | 1.56% | 1.11% | 2.10% | 618K | 135K | 1.14M | 11.79% | 3.57% |
| **News & Politics** | 198 | 1.60% | 1.10% | **1.08%** | 534K | 168K | 1.09M | **22.86%** | **18.38%** |

*\*`Weighted ER = sum(likes + comment_total) / sum(views) × 100`; `Weighted DR = sum(dislikes) / sum(likes + dislikes) × 100`. Kiểm chứng chéo cho thấy hai phát hiện quan trọng:*
- **Thứ hạng ER rất bền vững:** `Howto & Style` dẫn đầu và `Music`, `Comedy` giữ vị trí kế tiếp nhất quán trên cả **3 thước đo** (`Avg ER`, `Median ER`, `Weighted ER`).
- **Phân phối Views lệch phải cực mạnh ở `Music`:** Dù `Music` có `Avg Views` cao nhất (`1.44M`), **`Median Views` chỉ đạt `255K`** (`Mean / Median = 5.65×`) do bị kéo bởi một nhóm nhỏ MV siêu viral (`P90 = 3.03M`). Thực tế, **`Comedy` mới là danh mục có mức lượt xem điển hình cao nhất (`Median = 804K`, gấp `3.1×` trung vị của `Music`, và `P90 = 3.16M`)**.

### 3.2. Kiểm định Tương quan (Bootstrap 95% CI), Phân khúc & Kiểm soát Biến nhiễu (`n = 2,266` video)
![Correlation Analysis](reports/figures/03_sentiment_vs_engagement_correlation.png)
![Dominant Sentiment and View Tiers](reports/figures/04_dominant_sentiment_and_view_tiers.png)
![Confounding and Robustness Checks](reports/figures/07_confounding_and_robustness_checks.png)

### 3.3. Ma trận Hiệu suất & Xu hướng thời gian
![Marketing Decision Quadrant](reports/figures/06_marketing_quadrant_brand_safety.png)
![Daily Trending Trends](reports/figures/05_daily_trending_trends.png)

### 3.4. 4 Phát hiện Định lượng cốt lõi & Kiểm chứng Độ bền (kết hợp MongoDB Atlas)

1. **Hiệu suất danh mục & Sàng lọc sơ bộ bằng Z-score đồng trọng số (`Howto & Style`, `Music`, `Comedy`):**
   - Trong tập Trending 40 ngày, `Howto & Style` dẫn đầu nhất quán trên cả 3 cách tính **Public Engagement Rate** (`Avg 5.42%`, `Median 5.08%`, `Weighted 5.84%`, `Positive 54.28%`, `Weighted DR 2.31%`), `Comedy` dẫn đầu về lượt xem điển hình (`Median Views 804K`, `Weighted ER 4.65%`), còn `Music` dẫn đầu về đỉnh viral (`Avg Views 1.44M` nhưng `Median 255K`, `Weighted ER 5.15%`). *Lưu ý:* Đây là các chỉ số tương tác & cảm xúc tự nhiên thuận lợi — **chưa đủ kết luận danh mục "tối ưu để đầu tư Marketing"** khi thiếu dữ liệu mục tiêu chiến dịch, chi phí booking, Conversion và ROI.
   - **Ứng dụng qua MongoDB Pipeline 1** ([marketing_query_results.json](reports/marketing_query_results.json)): Lọc ra `80` kênh thỏa bộ ngưỡng heuristic cấu hình được (`ER >= 3%`, `Positive >= 45%`, `DR <= 5%`, `>= 2` video trending — neo quanh trung vị dữ liệu `Median ER = 3.09%`, `Median DR = 2.87%`) và xếp hạng Top 10 bằng **Equal-Weighted Standardized Z-Score (`(z_er + z_pos - z_dr)/3`)**. *Lưu ý quan trọng:* Z-score là **thước đo sàng lọc tương đối trong nhóm ứng viên đủ điều kiện**, **không** chứng minh chất lượng tuyệt đối hay hiệu quả booking kỳ vọng. Hệ thống bổ sung 3 lớp kiểm chứng:
     - *Kiểm tra độ nhạy trọng số:* **Spearman `ρ = 0.9438–0.9669`** khi dịch chuyển sang `50/25/25` cho từng trục.
     - *Kiểm tra độ nhạy ngưỡng đầu vào (`DR <= 3% / 5% / 7% / 10%`):* Quy mô nhóm ứng viên ổn định (`79 / 80 / 81 / 81` kênh), Top 10 trùng **`10/10`** ở `3%` và **`9/10`** ở `7%–10%` (chỉ thêm `Nyma Tang` thay `Peter McKinnon`).
     - *Kiểm tra phân tán & tập trung lượt xem (`ER Std` & `top_video_view_share_pct`):* Phát hiện rõ kênh phụ thuộc 1 video hit (`Peter Hollens` `2` video, 1 video chiếm **`85.8%`** views) so với kênh đều hơn (`Madelaine Petsch` `6` video, `ER 8.64% ± 1.63%`, `top_video_view_share = 44.5%`).
2. **Quan hệ Cảm xúc ↔ Public ER đứng vững sau khi kiểm soát Danh mục (nhưng KHÔNG khẳng định nhân quả):**
   - Trên toàn bộ `2,266` video: `Spearman(Dislike Ratio, ER) = -0.5685` (**95% Bootstrap CI `[-0.6044, -0.5346]`**, `p = 4.00e-237`) và `Spearman(Sentiment, ER) = +0.4551` (**95% CI `[+0.4196, +0.4891]`**, `p = 1.25e-130`).
   - **Kiểm soát biến nhiễu (`Category Stratification`, Biểu đồ 7A):** Khi tách riêng trong **cả 6/6 danh mục lớn nhất**, Median ER của nhóm `Positive` vẫn luôn cao hơn `Neutral` và `Negative` (`Comedy`: `5.62%` vs. `1.90%`; `Entertainment`: `3.28%` vs. `1.52%`; `People & Blogs`: `5.44%` vs. `1.00%`; `News & Politics`: `1.60%` vs. `1.26%`). Tuy nhiên do chưa kiểm soát quy mô fan trung thành và độ nổi tiếng creator, đây là **mối tương quan có điều kiện**, không kết luận nhân quả.
3. **Tách bạch Dissatisfaction / Controversy / Brand Safety & Sai số của `Negative %`:**
   - `Spearman(negative_pct, dislike_ratio) = +0.5760` (**95% Bootstrap CI `[+0.5442, +0.6075]`**, `p = 1.96e-246`). Tuy nhiên, kiểm định sai số dự đoán tuyến tính `DR ~ Neg%` chỉ đạt **`R² = 0.2865`**, **`MAE = 5.95 điểm %`**, **`RMSE = 10.70 điểm %`** (với các video có `Neg% ∈ [30%, 40%]`, `n = 195`, `Dislike Ratio` thật dao động rất rộng: P10–P90 từ `2.80%` đến `40.48%`).
   - Do đó, `Negative %` chỉ là **tín hiệu cảnh báo bổ trợ** để phát hiện phản ứng tiêu cực — **không đủ cơ sở thay thế trực tiếp `Dislike Ratio`** (đặc biệt khi dữ liệu gốc thu thập năm 2017 trước khi YouTube ẩn Dislike năm 2021). Tương tự, `Dislike Ratio` phản ánh **Audience Dissatisfaction** chứ không tự động đồng nghĩa **Brand Safety Risk**, và VADER chỉ đo sắc thái tổng thể chứ **không phân biệt đối tượng bị chỉ trích (Target of Sentiment / ABSA)** — ví dụ *"I hate this product, but I love the creator for being honest"*. Toàn bộ Top 10 cảnh báo `REVIEW_PRIORITY_1` từ MongoDB Pipeline 2 (`0.5×DR + 0.5×Neg`) đều cần **kiểm duyệt nội dung thủ công** để xác định rõ đối tượng bị chỉ trích và mức độ phù hợp thương hiệu.
4. **Phát hiện Category Composition Effect (Aggregation Bias) ở phân khúc Mid-Tier (`100K–500K` views):**
   - Nếu chỉ nhìn gộp toàn thị trường, nhóm `100K–500K` views có Median ER cao nhất (`3.62%`, và tương tự ở `50K–300K` hoặc tứ phân vị `Q2`). **Nhưng khi kiểm soát theo `category_name` (Biểu đồ 7B), `100K–500K` KHÔNG đứng #1 ở 4/6 danh mục lớn** (`Comedy`: `<100K` dẫn đầu `5.67%`; `Entertainment` & `Howto & Style`: `>1M` dẫn đầu `2.48%` & `5.52%`; `News & Politics`: `500K–1M` dẫn đầu `2.06%`). Hiệu ứng đỉnh ở dữ liệu gộp chủ yếu do **Category Composition Effect / Aggregation Bias** (`Howto & Style` có ER cao và tập trung nhiều vào `100K–500K`) — minh chứng vì sao không nên khuyến nghị Mid-Tier là phân khúc "tối ưu" khi chưa kiểm soát danh mục và chưa có dữ liệu chi phí.

---

## 4. Hướng dẫn tái lập (Quickstart)

```powershell
# 1. Tạo môi trường ảo và cài thư viện cốt lõi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Cấu hình MongoDB (chỉ cần cho Bước 5)
copy .env.example .env
# Điền MONGO_URI và MONGO_DB_NAME vào file .env

# 3. Đặt 3 file dữ liệu Kaggle (USvideos.csv, UScomments.csv, US_category_id.json) vào data/raw/

# 4. Chạy End-to-End Pipeline tự động (1 SparkSession + Validation Gate + Atomic Publish)
python run_pipeline.py                  # Thêm --force để chạy lại cùng fingerprint; --with-viz để chạy lại Notebook 02

# 5. Khởi chạy Watchdog tự động theo dõi data/raw/ (debounce 5s)
python watch_raw.py

# 6. Khởi chạy Streamlit Web App Dashboard & Upload Gate 3 file
streamlit run app.py

# 7. Chạy bộ kiểm thử tự động TC01–TC12
pytest -v tests/test_input_bundle_validation.py

# (Tùy chọn) Chạy riêng từng bước độc lập hoặc Benchmark
python src/01_data_ingestion.py
python src/02_data_cleaning.py
python src/03_analytics_nlp.py          # Thêm --audit nếu muốn đối chiếu 5,000 câu biên bằng RoBERTa
python src/04_benchmark.py
python src/05_mongodb_serving.py
```

---

## 5. Hạn chế phương pháp luận & Dữ liệu cần bổ sung (Honest Limitations)
- **Chất lượng nguồn dữ liệu & Snapshot Mismatch:**
  - *Lệch thời điểm thu thập giữa 2 file Kaggle:* Kiểm toán trong `02_visualization.ipynb` phát hiện **`413 / 2,266` video (`18.2%`)** có `analyzed_comments > comment_total` (và `4` video `comment_total = 0` nhưng vẫn có bình luận), do `UScomments.csv` tích lũy bình luận top qua nhiều ngày trending thay vì đồng bộ tuyệt đối với snapshot cuối cùng của `USvideos.csv`.
  - *Định nghĩa ER:* `ER = (likes + comment_total) / views × 100` là **tổng tương tác công khai (Public Engagement)** — bao gồm cả bình luận phàn nàn, chỉ trích và spam, không phải chỉ tương tác tích cực.
- **Khoảng cách giữa Organic Data Insight và Quyết định Kinh doanh đầy đủ:**
  - *Organic Trending ≠ Paid Advertising:* Dữ liệu phản ánh tương tác tự nhiên của video lọt Top Trending trong 40 ngày (năm 2017), **không** chứa chỉ số quảng cáo trả phí (`CPM`, `CPC`, `CTR`, `Conversion`, `ROAS`), bảng giá booking hay lịch sử các video không lên Trending của kênh.
  - *Dissatisfaction ≠ Controversy ≠ Brand Safety:* `Dislike Ratio` đo sự không hài lòng của khán giả; `Negative %` đo mức độ tiêu cực/tranh cãi (sai số dự đoán `DR` lớn: `R² = 0.2865`, `MAE = 5.95 pp`); cả hai chỉ là tín hiệu cảnh báo sơ bộ cần rà soát nội dung thủ công trước khi kết luận rủi ro thương hiệu.
- **Độ chính xác NLP, Target of Sentiment & vai trò tập Validation:** Tập `n = 100` (`97` video, `14/16` danh mục, Wilson 95% CI **`[56.3%, 74.5%]`** cho `66.0%` Accuracy, gán nhãn 1 người có hỗ trợ AI, chưa có multi-annotator Cohen's Kappa) được dùng để so sánh chọn mô hình (chưa có tập Test thứ 3 tách riêng) nên chỉ là **kiểm chứng định hướng sơ bộ**. Ngoài ra, VADER là Sentiment Analysis cấp bình luận, chưa phải **Aspect-Based Sentiment Analysis (ABSA)** nên không tách được cảm xúc hướng về creator vs. sản phẩm vs. chủ đề.
- **Vận hành MongoDB Zero-Downtime & Rollback:** `05_mongodb_serving.py` đã nâng cấp từ `delete_many + insert_many` sang cơ chế **Staging-to-Production (`<col>_staging_<run_id>` → kiểm tra đủ 100% document + chạy trước 2 Pipeline → atomic `renameCollection(..., dropTarget=True)` + cập nhật con trỏ `active_release`)**. Tuy nhiên, trên 4 collection độc lập vẫn đổi tên tuần tự trong vài mili-giây (không gom thành multi-document ACID transaction đa collection).
- **Phạm vi Benchmark:** Chạy trên 1 máy local (`14P / 20L`, `23.69 GB RAM`); riêng `Pandas 5M` hoàn tất 2/3 lần lặp (`494.02s` và `695.80s`, Run 3 dừng thủ công theo yêu cầu), trong khi `PySpark 5M` hoàn tất 3/3 lần (`154.28s ± 12.11s`).
- **Hướng mở rộng:** Bổ sung dữ liệu chi phí/chuyển đổi thực tế (YouTube Ads & rate card), lịch sử toàn kênh qua YouTube Data API, quy trình gán nhãn đa chuyên gia (Cohen's Kappa) và kiểm toán RoBERTa trên GPU.

