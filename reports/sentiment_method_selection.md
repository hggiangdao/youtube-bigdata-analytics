# Báo Cáo Đánh Giá & Lựa Chọn Phương Pháp Phân Tích Cảm Xúc

> **Tóm tắt điều hành (Executive Summary)**
> - **Mục tiêu:** Lựa chọn phương pháp phân tích cảm xúc (Sentiment Analysis) cân bằng tối ưu giữa độ chính xác và khả năng mở rộng cho pipeline PySpark `local[*]` trên **688.774 bình luận YouTube sạch**.
> - **Lựa chọn chính cho Pipeline (`src/03_analytics_nlp.py`):** **Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon)** — đạt **66.0% Accuracy (Wilson 95% CI `[56.3%, 74.5%]`) / 0.6532 Macro F1** trên tập Validation độc lập với Dev (`n = 100`), bảo toàn lớp `Neutral` tốt nhất (**69.2% Recall**), chạy nhẹ trên CPU và tuân thủ 100% tech stack tinh gọn của dự án.
> - **Phương án nâng cao / Kiểm toán chất lượng (Quality Audit):** **Cascading VADER + RoBERTa (`[-0.35, +0.45]`)** — đạt **69.0% Accuracy (`[59.4%, 77.2%]`) / 0.6801 Macro F1** (+3 câu so với Tuned VADER), nhưng **kiểm định cặp McNemar cho `p = 0.6291` (không có ý nghĩa thống kê)** trong khi chi phí CPU trên benchmark cục bộ cao hơn **~190 lần** và lớp `Neutral` vẫn còn tỷ lệ lỗi cao (**51.3% Recall**).

---

## 1. Thiết lập thực nghiệm & Quy chuẩn đánh giá

### 1.1. Dữ liệu kiểm chứng & Tính độc lập
| Tập dữ liệu | Nguồn file | Quy mô & Phân bố nhãn (`Pos / Neu / Neg`) | Vai trò trong thực nghiệm |
| :--- | :--- | :---: | :--- |
| **Tập Dev** | `reports/vader_validation_sample_50.csv` | `50` dòng (`23 / 18 / 9`) | Phân tích lỗi, xây dựng Custom Lexicon và đề xuất ngưỡng phân loại |
| **Tập Validation (Model Selection)** | `reports/vader_validation_sample_100_new.csv` | `100` dòng (`41 / 39 / 20`) — **`97` video khác nhau, `14/16` danh mục, `100` bình luận không trùng** | So sánh & chọn cấu hình mô hình (độc lập với Dev — **0** trùng lặp; lấy mẫu ngẫu nhiên đơn không hoàn lại) |

- **Tách bạch vai trò Validation vs. Final Test Set:** Toàn bộ tham số — gồm Custom Lexicon (`meh: -1.5`, `spoiler/spoilers: -1.5`, `bleeding: -2.0`, `sleazy: -2.5`, `:c: -2.0`), ngưỡng VADER (`±0.25`, `+0.40 / -0.25`) và vùng ranh giới Cascading (`[-0.35, +0.45]`) — đều được **cố định trước** khi chạy trên tập 100 dòng (không dùng tập 100 dòng để chỉnh threshold hay thêm từ mới). Tuy nhiên, vì kết quả trên tập 100 dòng **được dùng để so sánh và lựa chọn mô hình cuối cùng** (và dự án chưa tách thêm một tập Test thứ 3 hoàn toàn chưa từng chạm tới), tập 100 dòng đóng vai trò chính xác là **Validation / Model-Selection Set** thay vì một Final Unbiased Test Set hoàn toàn độc lập. Ngoài ra, 6 từ lóng được rút từ tập Dev (`n = 50`) nên đóng góp tổng quát hóa của riêng 6 từ này trên 689K dòng chỉ mang tính định hướng sơ bộ.
- **Quy trình gán nhãn & Giới hạn Aspect / Target of Sentiment:** Nhãn được gán theo 3 mức (`Positive`: khen/ủng hộ rõ ràng; `Negative`: chê/chỉ trích/phẫn nộ; `Neutral`: câu hỏi, mô tả trung tính, timestamp, không rõ thái độ) bởi 1 người rà soát có sự hỗ trợ của AI thay vì nhiều chuyên gia gán nhãn độc lập — do đó **chưa có chỉ số đồng thuận liên người gán nhãn (inter-annotator Cohen's Kappa)**. Quan trọng hơn, mô hình sentiment cấp độ bình luận chỉ đo **sắc thái tổng thể**, **không xác định được đối tượng bị chỉ trích (target of sentiment / Aspect-Based Sentiment Analysis)** — ví dụ câu *"I hate this product, but I love the creator for being honest"* mang cảm xúc trái chiều giữa sản phẩm và creator.
- **Khoảng tin cậy & Kiểm định cặp McNemar:** Trên `n = 100` mẫu, khoảng tin cậy **Wilson 95% CI** của Tuned VADER bất đối xứng (`66.0%`) là **`[56.3%, 74.5%]`** và của Cascading (`69.0%`) là **`[59.4%, 77.2%]`**. So sánh dự đoán theo cặp bằng **Exact McNemar's test** (`b = 10` câu Cascading cứu VADER, `c = 7` câu Cascading làm sai ngược VADER) cho **`p = 0.6291` (`χ²_cc = 0.2353`)** → mức tăng `+3` điểm phần trăm **không có ý nghĩa thống kê**. Vì vậy, tập Validation `n = 100` chỉ đóng vai trò **kiểm chứng định hướng sơ bộ (preliminary directional validation)**, chưa đủ cơ sở khẳng định độ chính xác tuyệt đối trên toàn bộ `688.774` bình luận.

### 1.2. Môi trường đo & Quy ước thời gian
- **Phần cứng & cấu hình:** CPU local (`20` luồng logic), đo thời gian suy luận bằng `time.perf_counter()`. Các mô hình Transformer (`cardiffnlp/twitter-roberta-base-sentiment-latest`, `lxyuan/distilbert-base-multilingual-cased-sentiments-student`) nạp từ cache cục bộ (`~0.55s–0.58s`) và chạy suy luận PyTorch đa luồng CPU với `batch_size = 16`, `truncation = True`, `max_length = 512`.
- **Quy ước thời gian ngoại suy:** Mọi mốc thời gian cho `691.000` dòng trong các bảng dưới đây đều là **thời gian ước tính ngoại suy tuyến tính** (`t_n / n × 691.000`) từ micro-benchmark cục bộ, **không phải** thời gian xử lý thực tế toàn tập. Khi vận hành thực tế, tốc độ có thể biến động tùy vào `batch_size`, số lượng worker, I/O đĩa và tài nguyên RAM.
- **Tách bạch phạm vi so sánh:** Tỷ lệ chênh lệch tốc độ giữa các mô hình (ví dụ **~190 lần** giữa Cascading `2.2024s` và Tuned VADER `0.0116s`) chỉ áp dụng trong **cùng một tập benchmark cục bộ**, không so sánh chéo với thời gian chạy trọn pipeline PySpark `local[*]` thực tế đã đo ở Bước 3 (**42.72 giây** cho `688.774` bình luận sạch, bao gồm đọc Parquet, Broadcast Join, UDF và tổng hợp) do kiến trúc thực thi khác nhau.

---

## 2. Kết quả thử nghiệm & Tinh chỉnh trên Tập Dev (`n = 50`)

### 2.1. Bảng so sánh định lượng
| Phương pháp | Accuracy | Macro F1 | Đúng / 50 | Thời gian benchmark (50 dòng) | Thời gian ước tính ngoại suy tuyến tính (691.000 dòng) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| NLTK VADER gốc (`±0.05`) | 66.0% | 0.6021 | 33 / 50 | 0.0060s | ~1.4 phút *(1 luồng Python)* |
| NLTK VADER + xóa Stop Words & dấu câu (`±0.05`) | 68.0% | 0.6347 | 34 / 50 | 0.0042s | ~57.6 giây *(1 luồng Python)* |
| `vaderSentiment` Baseline (`±0.05`) | 66.0% | 0.5811 | 33 / 50 | 0.0032s | ~43.8 giây *(1 luồng Python)* |
| Tuned VADER đối xứng (`±0.25` + Custom Lexicon) | 74.0% | 0.7049 | 37 / 50 | 0.0036s | ~49.8 giây *(1 luồng Python)* |
| Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon) | 74.0% | 0.7090 | 37 / 50 | 0.0029s | ~39.5 giây *(1 luồng Python)* |
| **RoBERTa (`twitter-roberta-base-sentiment-latest`, CPU)** | **84.0%** | **0.8241** | **42 / 50** | 4.1898s | ~16.08 giờ *(PyTorch CPU, ~11.9 dòng/giây)* |

### 2.2. Chi tiết Precision / Recall / F1 theo từng lớp
*(Định dạng mỗi ô: `P / R / F1`; số mẫu thực tế: Positive `23`, Neutral `18`, Negative `9`)*

| Phương pháp | Positive (`P / R / F1`) | Neutral (`P / R / F1`) | Negative (`P / R / F1`) | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| NLTK VADER gốc (`±0.05`) | 0.66 / 0.83 / 0.73 | 0.69 / 0.61 / 0.65 | 0.60 / 0.33 / 0.43 | 0.6021 |
| NLTK VADER + xóa Stop Words & dấu câu | 0.73 / 0.83 / 0.78 | 0.65 / 0.61 / 0.63 | 0.57 / 0.44 / 0.50 | 0.6347 |
| `vaderSentiment` Baseline (`±0.05`) | 0.65 / 0.96 / 0.77 | 0.80 / 0.44 / 0.57 | 0.50 / 0.33 / 0.40 | 0.5811 |
| Tuned VADER đối xứng (`±0.25`) | 0.69 / 0.96 / 0.80 | 0.91 / 0.56 / 0.69 | 0.71 / 0.56 / 0.63 | 0.7049 |
| Tuned VADER bất đối xứng (`+0.40 / -0.25`) | 0.70 / 0.91 / 0.79 | 0.85 / 0.61 / 0.71 | 0.71 / 0.56 / 0.63 | 0.7090 |
| **RoBERTa (CPU)** | **0.85 / 0.96 / 0.90** | **0.92 / 0.67 / 0.77** | **0.73 / 0.89 / 0.80** | **0.8241** |

### 2.3. Rút kinh nghiệm từ phân tích lỗi trên Tập Dev
1. **`nltk.sentiment.vader` vs. `vaderSentiment`:** Hai thư viện cùng đạt `66.0%` ở ngưỡng `±0.05`, nhưng `nltk` tụt Recall lớp `Positive` (`82.6%` vs. `95.7%`) vì không có bộ từ điển ~3.500+ Unicode emoji (`😍`, `❤️`, `👏`, `😂`). Ví dụ bình luận khen bằng tiếng Bồ Đào Nha kèm chuỗi emoji `😘🤗🙌🙏👏` bị `nltk` chấm `0.0000` (`Neutral`), trong khi `vaderSentiment` nhận diện đúng `Positive` (`+0.8860`).
2. **Không nên xóa Stop Words & dấu câu trước VADER:** Bộ Stop Words tiếng Anh của NLTK chứa các từ phủ định (`not`, `no`, `don't`, `never`), từ cường độ (`very`, `so`), liên từ đối lập (`but`) và cả từ `"won"` (làm câu `"japan should of won..."` bị xóa mất động từ chính); xóa dấu câu còn phá hủy quy tắc khuếch đại dấu `!` và emoticon (`:c`, `<3`). Mức tăng `+1` câu trên 50 mẫu chỉ là nhiễu ngẫu nhiên và vẫn thấp hơn rõ so với Tuned `vaderSentiment` (`74.0%`).
3. **5 ví dụ tiêu biểu nơi VADER mặc định sai nhưng RoBERTa đúng:**
   - **Mỉa mai (Sarcasm):** `"who cares ? a fat ,wealthy ,sleazy guy. how shocking! let's obsess over it. get lives people."` → Manual: `Negative` | Baseline: `Positive` (`+0.27`) | Tuned VADER: `Negative` (`-0.46`, **đã sửa nhờ thêm `sleazy`**) | RoBERTa: `Negative` (`0.93`).
   - **Thành ngữ YouTube:** `"my ears are bleeding"` → Manual: `Negative` | Baseline: `Neutral` (`0.00`) | Tuned VADER: `Negative` (`-0.46`, **đã sửa nhờ thêm `bleeding`**) | RoBERTa: `Negative` (`0.79`).
   - **Phàn nàn dài xen từ tích cực (`spoilers`):** `"dude, officially edit this video with a warming that you are going to give away spoilers of breaking bad and game of thrones... these are the best ones so do it and be responsible."` → Manual: `Negative` | Baseline & Tuned VADER: `Positive` (bị các từ `'best'`, `'responsible'` kéo điểm lên) | RoBERTa: `Negative` (`0.80`).
   - **Đánh giá chê dài mở đầu bằng `meh`:** `"meh. will give this series a pass... adding an unnecessary red dot... hopefully the series 4 would give me more reason to upgrade."` → Manual: `Negative` | Baseline & Tuned VADER: `Positive` (bị `'leaders'`, `'revolutionary'`, `'hopefully'` kéo điểm) | RoBERTa: `Negative` (`0.64`).
   - **Công kích gián tiếp không có từ khóa tiêu cực rõ:** `"if he couldn't put a ball into a net he'd be hang out on welfare selling dope."` → Manual: `Negative` | Baseline & Tuned VADER: `Neutral` (`0.00`) | RoBERTa: `Negative` (`0.86`).

---

## 3. Kiểm chứng độc lập trên Tập Holdout (`n = 100`)

### 3.1. Bảng so sánh định lượng
| Phương pháp | Accuracy | Macro F1 | Đúng / 100 | Thời gian benchmark (100 dòng) | Thời gian ước tính ngoại suy tuyến tính (691.000 dòng) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `vaderSentiment` Baseline (`±0.05`) | 61.0% | 0.6049 | 61 / 100 | 0.0119s | ~1.4 phút *(1 luồng Python)* |
| Tuned VADER đối xứng (`±0.25` + Custom Lexicon) | 64.0% | 0.6353 | 64 / 100 | 0.0116s | ~1.3 phút *(1 luồng Python)* |
| **Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon)** | **66.0%** | **0.6532** | **66 / 100** | **0.0116s** | **~1.3 phút** *(1 luồng Python)* |
| DistilBERT Multilingual (`lxyuan/distilbert-multilingual`, CPU) | 52.0% | 0.4542 | 52 / 100 | 4.5643s | ~8.76 giờ *(PyTorch CPU, ~21.9 dòng/giây)* |
| **Cascading VADER + RoBERTa (`[-0.35, +0.45]`)** | **69.0%** | **0.6801** | **69 / 100** | 2.2024s | ~4.23 giờ *(chuyển 54/100 = 54.0% sang RoBERTa)* |

### 3.2. Chi tiết Precision / Recall / F1 theo từng lớp
*(Định dạng mỗi ô: `P / R / F1`; số mẫu thực tế: Positive `41`, Neutral `39`, Negative `20`)*

| Phương pháp | Positive (`P / R / F1`) | Neutral (`P / R / F1`) | Negative (`P / R / F1`) | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| `vaderSentiment` Baseline (`±0.05`) | 0.66 / 0.71 / 0.68 | 0.58 / 0.49 / 0.53 | 0.57 / 0.65 / 0.60 | 0.6049 |
| Tuned VADER đối xứng (`±0.25`) | 0.68 / 0.68 / 0.68 | 0.60 / 0.62 / 0.61 | 0.63 / 0.60 / 0.62 | 0.6353 |
| **Tuned VADER bất đối xứng (`+0.40 / -0.25`)** | **0.75 / 0.66 / 0.70** | **0.60 / 0.69 / 0.64** | **0.63 / 0.60 / 0.62** | **0.6532** |
| DistilBERT Multilingual | 0.65 / 0.78 / 0.71 | 0.60 / 0.08 / 0.14 | 0.37 / 0.85 / 0.52 | 0.4542 |
| **Cascading VADER + RoBERTa (`[-0.35, +0.45]`)** | **0.73 / 0.80 / 0.77** | **0.74 / 0.51 / 0.61** | **0.57 / 0.80 / 0.67** | **0.6801** |

### 3.3. Bóc tách hiệu năng Cascading (`[-0.35, +0.45]`) & Điểm yếu lớp `Neutral`
| Tầng xử lý trong Cascading | Số câu | Đúng | Sai | Tỷ lệ đúng | Ghi chú đối chiếu |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tầng 1 — Tuned VADER tự chốt** (`compound > +0.45` hoặc `< -0.35`) | 46 | 32 | 14 | 69.6% | Không qua RoBERTa |
| **Tầng 2 — RoBERTa chấm lại** (`-0.35 <= compound <= +0.45`) | 54 | 37 | 17 | 68.5% | Tuned VADER (`+0.40/-0.25`) đúng `34/54` (`63.0%`) → RoBERTa cứu `10` câu, làm sai ngược `7` câu (**lời ròng `+3` câu**) |
| **Tổng hệ thống Cascading** | **100** | **69** | **31** | **69.0%** | Riêng phần suy luận RoBERTa trên 54 câu tốn `2.1896s` / `2.2024s` |

**Phân tích các nguyên nhân sai số chính trên tập Holdout:**
1. **Phân hóa hiệu năng mạnh ở lớp `Neutral`:** Dù Cascading VADER + RoBERTa đạt tổng thể **69.0% Accuracy / 0.6801 Macro F1**, mô hình chỉ mạnh ở hai cực `Positive` (**`33/41 = 80.5%` Recall**, F1 `0.77`) và `Negative` (**`16/20 = 80.0%` Recall**, F1 `0.67`), còn lớp **`Neutral` chỉ đạt `20/39 = 51.3%` Recall** (F1 `0.61`) — gần một nửa (`19/39`) bình luận trung tính bị đoán lệch sang `Positive` (`11`) hoặc `Negative` (`8`). Ngược lại, **Tuned VADER bất đối xứng (`+0.40 / -0.25`)** giữ lớp `Neutral` ổn định hơn rõ rệt (**`27/39 = 69.2%` Recall**).
2. **Điểm đúng và điểm sai cụ thể của Cascading (`31` lỗi = `17` ở Tầng 2 + `14` ở Tầng 1):**
   - *Cứu được (`10` câu):* `6` câu khen/hào hứng ngắn mà VADER chấm ~`0.00` (`"11 on trending 🤑"`, `"level up a classic crisp sandwich!!!"`, `"i’m so glad i accidentally clicked on this"`) và `4` câu chê thiếu từ khóa VADER (`"you're a garbage person."`, `"schools now are more segregated? i don't think so."`).
   - *Tầng 2 RoBERTa sai (`17` lỗi):* Gồm `7` câu VADER vốn đúng nhưng bị RoBERTa kéo lệch cực tính (chủ yếu câu đùa/thán từ trung tính như `"sorry, i don't speak spanish."`, `"1998... bunny noooooo!! i wasn't even born yet!"`, `"ggg !!!!!!"`), cộng thêm nhóm bình luận **phi tiếng Anh** (tiếng Bồ Đào Nha, tiếng Hàn) bị cả hai mô hình tiếng Anh chấm `Neutral`.
   - *Tầng 1 VADER "lọt lưới" (`14` lỗi):* Gồm `11` câu `Neutral` dài/xin subscribe bị chấm vượt ngưỡng (`> +0.45` hoặc `< -0.35`), `2` câu khen dùng emoji khóc vui (`"insanely talented 😭😭😭"` bị chấm `-0.72`), và `1` câu chê Apple dài xen nhiều từ tích cực (`+0.49`).
3. **Vì sao loại DistilBERT Multilingual (`52.0%` / Macro F1 `0.4542`):** Mô hình này được huấn luyện chủ yếu từ review sản phẩm có phân cực mạnh nên gần như xóa sổ lớp `Neutral` (`3/39 = 7.7%` Recall), trong khi thời gian ước tính ngoại suy tuyến tính vẫn tới **~8.76 giờ** trên CPU.

---

## 4. So sánh tổng hợp Ưu & Nhược điểm

| Tiêu chí | NLTK VADER (`±0.05`) | `vaderSentiment` (Baseline / Tuned) | Transformer (RoBERTa / DistilBERT / Cascading) |
| :--- | :--- | :--- | :--- |
| **Chất lượng mô hình (Model Quality)** | Dev: `66.0%–68.0%` (F1 `0.60–0.63`). Thiếu Unicode emoji; xóa Stop Words phá vỡ quy tắc phủ định của VADER. | Holdout: Baseline `61.0%` (F1 `0.60`) → đối xứng `64.0%` (F1 `0.64`) → **bất đối xứng `66.0%` (F1 `0.65`)**; giữ lớp `Neutral` tốt nhất (`69.2%` Recall). | **Cascading VADER + RoBERTa** đạt cao nhất trên Holdout (`69.0%`, F1 `0.68`, `Pos/Neg` Recall ~80%, nhưng `Neutral` Recall chỉ `51.3%`). DistilBERT Multilingual kém nhất (`52.0%`, F1 `0.45`). |
| **Tốc độ & Tài nguyên CPU (Scalability)** | Nhanh *(ước tính ngoại suy tuyến tính ~57.6s–1.4 phút / 691K dòng)*, RAM < 50 MB. | Rất nhanh *(ước tính ngoại suy tuyến tính ~39.5s–1.3 phút / 691K dòng; chạy thực tế trọn pipeline PySpark `local[*]` ở Bước 3 mất **42.72 giây** cho 688.774 dòng)*, RAM < 50 MB. | Chậm trên CPU *(ước tính ngoại suy tuyến tính cho 691K dòng: RoBERTa full **~16.08 giờ**, DistilBERT **~8.76 giờ**, Cascading **~4.23 giờ**)*; tiêu tốn ~1.5–2.5 GB RAM/process. |
| **Triển khai trong PySpark** | Phải thêm thư viện `nltk` và gói dữ liệu vào từng worker (ngoài 9 thư viện gốc). | **Tối ưu nhất:** Thuộc sẵn tech stack gốc (`vaderSentiment`), dùng PySpark UDF worker-level singleton, chỉ cần `lexicon.update(...)` 1 lần/worker và cập nhật ngưỡng trong `config/config.py`. | Khó mở rộng trên CPU local: mỗi worker PySpark nạp riêng bản sao trọng số ~500 MB dễ gây OOM và phải mở rộng tech stack thêm `torch` + `transformers`. |

---

## 5. Kết luận & Đề xuất triển khai cuối cùng

Tổng hợp kết quả từ tập Dev (`n = 50`) và tập Holdout độc lập (`n = 100`) cho thấy: **Tuned VADER bất đối xứng (`+0.40 / -0.25`) cho kết quả tốt hơn bản đối xứng (`±0.25`) trên tập Holdout, tăng 2 điểm phần trăm Accuracy (`66.0%` vs. `64.0%`) và cải thiện Macro F1 (`0.6532` vs. `0.6353`). Tuy nhiên, với kích thước mẫu `n = 100`, mức chênh lệch `2/100` câu này chưa đủ để khẳng định ưu thế có ý nghĩa thống kê.**

Trong khi đó, **Cascading VADER + RoBERTa (`[-0.35, +0.45]`)** đạt độ chính xác cao hơn `3` điểm phần trăm trên tập Validation sơ bộ (`69.0%` vs. `66.0%`, Macro F1 `0.6801` vs. `0.6532`), **nhưng kiểm định cặp Exact McNemar (`b = 10, c = 7`) cho `p = 0.6291` — mức cải thiện chưa được chứng minh có ý nghĩa thống kê**. Đồng thời, trên cùng tập benchmark 100 mẫu cục bộ, Cascading tốn `2.2024s` so với `0.0116s` của Tuned VADER (**chênh lệch ~190 lần** trên cùng benchmark cục bộ, không so sánh chéo với thời gian chạy trọn pipeline PySpark thực tế `42.72s–53.50s`). Do đó, Tuned VADER được giữ làm pipeline chính.

Trên cơ sở đánh đổi giữa độ chính xác, chi phí CPU và tính gọn nhẹ của kiến trúc Big Data, báo cáo chốt **2 phương án rõ ràng**:

1. **Lựa chọn chính cho Pipeline Big Data (`src/03_analytics_nlp.py`):** **Tuned VADER bất đối xứng (`Positive >= +0.40`, `Negative <= -0.25` + Custom YouTube Lexicon)**
   - **Chỉ số Holdout (`n = 100`, kiểm chứng sơ bộ):** `66.0%` Accuracy (**Wilson 95% CI `[56.3%, 74.5%]`**) | `0.6532` Macro F1 | `69.2%` Neutral Recall *(cao nhất trong nhóm VADER)*.
   - **Lý do chọn:** Gọn nhẹ, tiêu thụ RAM rất thấp, không cần đưa Transformer vào pipeline chính, tuân thủ 100% tech stack giới hạn trong `project-rules.md` và phù hợp nhất để chạy trọn bộ ~689.000 bình luận trên PySpark `local[*]`.
2. **Phương án nâng cao / Kiểm toán chất lượng (Quality Audit):** **Cascading Boundary Routing (`Tuned VADER + RoBERTa` cho vùng `[-0.35, +0.45]`)**
   - **Chỉ số Holdout (`n = 100`, kiểm chứng sơ bộ):** `69.0%` Accuracy (**Wilson 95% CI `[59.4%, 77.2%]`**) | `0.6801` Macro F1 | `51.3%` Neutral Recall *(cao nhất trong các phương pháp được báo cáo)*.
   - **Lý do & phạm vi:** Phù hợp khi cần kiểm toán chất lượng trên tập con (ví dụ Top bình luận nhiều tương tác nhất) nhằm tận dụng Recall cao ở `Positive`/`Negative` (~80%), nhưng chi phí CPU cao hơn đáng kể (thời gian ước tính ngoại suy tuyến tính **~4.23 giờ** cho 691.000 dòng) và lớp `Neutral` vẫn còn tỷ lệ sai số cao.

---

## Phụ lục: Chi tiết Confusion Matrices

*(Quy ước thống nhất cho mọi bảng: Hàng = nhãn thực tế `manual_label`, Cột = nhãn mô hình dự đoán; các ô đường chéo **in đậm** là số câu dự đoán đúng.)*

### A. Tập Dev (`n = 50`)

#### A.1. NLTK VADER gốc (`±0.05`)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **19** | 3 | 1 | 23 |
| **Neutral** | 6 | **11** | 1 | 18 |
| **Negative** | 4 | 2 | **3** | 9 |

#### A.2. NLTK VADER + xóa Stop Words & dấu câu (`±0.05`)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **19** | 3 | 1 | 23 |
| **Neutral** | 5 | **11** | 2 | 18 |
| **Negative** | 2 | 3 | **4** | 9 |

#### A.3. `vaderSentiment` Baseline (`±0.05`)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **22** | 0 | 1 | 23 |
| **Neutral** | 8 | **8** | 2 | 18 |
| **Negative** | 4 | 2 | **3** | 9 |

#### A.4. Tuned VADER đối xứng (`±0.25` + Custom Lexicon)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **22** | 0 | 1 | 23 |
| **Neutral** | 7 | **10** | 1 | 18 |
| **Negative** | 3 | 1 | **5** | 9 |

#### A.5. Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **21** | 1 | 1 | 23 |
| **Neutral** | 6 | **11** | 1 | 18 |
| **Negative** | 3 | 1 | **5** | 9 |

#### A.6. RoBERTa (`twitter-roberta-base-sentiment-latest`, CPU)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **22** | 1 | 0 | 23 |
| **Neutral** | 3 | **12** | 3 | 18 |
| **Negative** | 1 | 0 | **8** | 9 |

### B. Tập Holdout độc lập (`n = 100`)

#### B.1. `vaderSentiment` Baseline (`±0.05`)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **29** | 9 | 3 | 41 |
| **Neutral** | 13 | **19** | 7 | 39 |
| **Negative** | 2 | 5 | **13** | 20 |

#### B.2. Tuned VADER đối xứng (`±0.25` + Custom Lexicon)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **28** | 10 | 3 | 41 |
| **Neutral** | 11 | **24** | 4 | 39 |
| **Negative** | 2 | 6 | **12** | 20 |

#### B.3. Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **27** | 11 | 3 | 41 |
| **Neutral** | 8 | **27** | 4 | 39 |
| **Negative** | 1 | 7 | **12** | 20 |

#### B.4. DistilBERT Multilingual (`lxyuan/distilbert-multilingual`, CPU)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **32** | 1 | 8 | 41 |
| **Neutral** | 15 | **3** | 21 | 39 |
| **Negative** | 2 | 1 | **17** | 20 |

#### B.5. Cascading VADER + RoBERTa (`[-0.35, +0.45]`)
| Thực tế \ Dự đoán | Positive | Neutral | Negative | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | **33** | 4 | 4 | 41 |
| **Neutral** | 11 | **20** | 8 | 39 |
| **Negative** | 1 | 3 | **16** | 20 |
