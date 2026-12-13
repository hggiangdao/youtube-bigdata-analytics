# Báo Cáo Kiểm Thử Thực Tế: Input Bundle Validation, Atomic Publish & Lock Concurrency (TC01–TC12)

## 1. Môi trường kiểm thử thực tế
- **Hệ điều hành:** Windows 11 (`win32`)
- **Python:** `3.10.11` (`d:\data_ana_big\.venv\Scripts\python.exe`)
- **Framework kiểm thử:** `pytest 9.2.0`
- **File test:** `tests/test_input_bundle_validation.py`
- **Tổng thời gian thực thi suite:** **`60.52 giây`** (`13 / 13` test cases **PASSED**, `0 FAILED`, `0 SKIPPED`)
- **Lệnh chạy thực tế:** `python -m pytest -v tests/test_input_bundle_validation.py`

---

## 2. Kết quả chi tiết theo từng kịch bản (TC01 – TC12)

| ID | Nhóm kiểm thử | Mô tả kịch bản | Trạng thái | Ghi chú & Cơ chế kiểm chứng |
| :---: | :---: | :--- | :---: | :--- |
| **TC01** | Unit | Đủ 3 file hợp lệ, distinct `video_id` overlap `100%` | **PASS** | `status == "VALID"`, trả về SHA-256 `bundle_fingerprint` (64 hex), đủ 5 chỉ số overlap (`5/5 = 100.0%`), `errors == []`. |
| **TC02** | Unit | Đủ 3 file nhưng distinct `video_id` overlap `< 80%` (`40.0%`) | **PASS** | `status == "INVALID"`, `is_valid is False`, báo lỗi overlap rõ ràng. |
| **TC03** | Unit | Thiếu `UScomments.csv` | **PASS** | `status == "INCOMPLETE"`, `bundle_fingerprint is None`, không báo lỗi giả kiểu schema. |
| **TC04** | Unit | File kích thước `0 bytes` (`UScomments.csv`) | **PASS** | `status == "INVALID"`, phát hiện `size_bytes == 0` ngay tại Layer 1. |
| **TC05** | Unit | Thiếu cột bắt buộc `video_id` trong `USvideos.csv` | **PASS** | `status == "INVALID"`, `missing_columns` chứa `"video_id"`. |
| **TC06** | Unit | `US_category_id.json` không có key `"items"` dạng list | **PASS** | `status == "INVALID"`, bắt lỗi cấu trúc JSON ở Layer 2. |
| **TC07** | Unit | File đang được copy (luồng nền ghi thêm byte giữa các nhịp polling) | **PASS** | `status == "WAITING"` (không phải `"INVALID"`), `bundle_fingerprint is None`, `errors == []`, có warning file đang thay đổi kích thước. |
| **TC08** | Unit | Chênh lệch `mtime` vượt ngưỡng (`1800s > 600s`) | **PASS** | Kiểm chứng cả 2 policy: `strict_mtime=False` → `VALID` + `warning`; `strict_mtime=True` → `INVALID` + `error`. |
| **TC09** | Unit | `category_id = 999` không khớp `US_category_id.json` | **PASS** | Kiểm chứng cả 2 policy: `strict_category_match=False` → `VALID` + `warning` (`unmatched_category_ids=[999]`, không sửa file gốc); `strict_category_match=True` → `INVALID`. |
| **TC10** | Integration | Upload/staging thất bại validation (overlap `0%`) | **PASS** | `run_end_to_end_pipeline` trả `INVALID`, giữ nguyên 100% byte của `raw_dir`, `aggregated_dir`, `.last_processed_manifest.json`; tự dọn thư mục staging lỗi và giải phóng lock. |
| **TC11** | Integration | Bundle hợp lệ nhưng pipeline lỗi giữa chừng (lỗi mô phỏng ở Step 5 MongoDB sau khi đã staging 4 collection) | **PASS** | `run_end_to_end_pipeline` trả `FAILED`, xác nhận `promote_staging_to_active` KHÔNG được gọi, cả 4 collection `*_staging_*` được `drop_collection`, giữ nguyên 100% `raw_dir`, `aggregated_dir` và manifest cũ, dọn sạch staging & lock. *(Lưu ý minh bạch: TC11 dùng mock cho PySpark & PyMongo để cô lập fault injection tốc độ cao).* |
| **TC12** | Concurrency | 2 tiến trình OS thực (`subprocess.Popen`) cạnh tranh đồng thời `.pipeline.lock` | **PASS** | Đúng **1** tiến trình `ACQUIRED` qua `os.open(..., O_CREAT | O_EXCL)`, tiến trình thứ 2 bị chặn an toàn với `LOCKED` (`PipelineLockError`) kèm `owner_pid`; sau khi kết thúc lock tự giải phóng sạch. |
| **TC12b** | Concurrency (Bổ sung) | Stale lock với PID đã chết (`pid = 99999999`) | **PASS** | `psutil.pid_exists()` xác minh tiến trình không còn tồn tại → thu hồi stale lock an toàn và cấp lock mới cho tiến trình hiện tại. |

---

## 3. Kiểm chứng bổ sung trên dữ liệu thật (~72 MB) & Thành phần ngoài Unit Test
- **Single Gatekeeper `validate_input_bundle()` trên bộ dữ liệu Kaggle thật (`data/raw/`):** **PASS** trong **`12.40s`** (`status = "VALID"`, `overlap_rate = 100.0%` trên `2,266 / 2,266` distinct comment `video_id`, `distinct_video_ids = 2,364`, `mtime_diff = 0.03s`, phát hiện minh bạch `20` dòng có NUL byte và `12/6` dòng lỗi numeric nằm trong ngưỡng `>= 99%` nên chuyển sang `warnings` để Bước 2 lọc).
- **Zero-Downtime MongoDB Atlas Promotion (`src/05_mongodb_serving.py`):** **PASS** trên MongoDB Atlas thật (`9.51s`), xác nhận cơ chế `mode=renameCollection` chuyển đổi nguyên tử 4 collection staging (`2,398` documents, xác minh khớp 100%) + cập nhật con trỏ `active_release`.
- **End-to-End Orchestrator `python run_pipeline.py --force` trên toàn bộ bộ dữ liệu thật (~72 MB, 688.774 bình luận sạch):** **PASS** trong **`204.04s`** (`run_id = run_20261213T124621Z_6792df`) — chạy trọn vẹn Validation Gate → 1 `SparkSession` (Steps `01 → 02 → 03`) → Staging → Zero-Downtime MongoDB Atlas `renameCollection` (`2,398` docs + con trỏ `active_release`) → Backup `data/backup/run_20261213T124621Z_6792df` → Publish → ghi `.last_processed_manifest.json` → tự dọn staging & giải phóng `.pipeline.lock`.
- **Streamlit Web App Server Smoke Test (`streamlit run app.py`):** **PASS** (`/_stcore/health` trả `HTTP 200 ok` trong `17s`, cú pháp sạch, có fallback JSON tự động khi offline).
- **Streamlit UI Interactive Browser Click/Upload E2E Test:** **NOT TESTED** trong phạm vi `pytest` headless (cần thao tác chọn 3 file trực tiếp trên trình duyệt tại `http://localhost:8501` sau khi chạy `streamlit run app.py`).
