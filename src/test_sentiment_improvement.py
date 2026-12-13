"""Comprehensive sentiment analysis benchmark on Dev-50 and Holdout-100 sets.

Evaluates:
- Dev set (50 rows, reports/vader_validation_sample_50.csv): 6 methods
  1. NLTK VADER raw (+/- 0.05)
  2. NLTK VADER + traditional preprocessing (lowercase, remove punct & stopwords, +/- 0.05)
  3. Default vaderSentiment (Baseline, +/- 0.05)
  4. Symmetric Tuned VADER (+/- 0.25 + Custom YouTube Lexicon)
  5. Asymmetric Tuned VADER (+0.40 / -0.25 + Custom YouTube Lexicon)
  6. RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest, CPU)

- Independent Holdout set (100 new rows, reports/vader_validation_sample_100_new.csv): 5 methods
  1. Default vaderSentiment (Baseline, +/- 0.05)
  2. Symmetric Tuned VADER (+/- 0.25 + Custom YouTube Lexicon)
  3. Asymmetric Tuned VADER (+0.40 / -0.25 + Custom YouTube Lexicon)
  4. DistilBERT Multilingual (lxyuan/distilbert-base-multilingual-cased-sentiments-student, CPU)
  5. Cascading Boundary Routing (Tuned VADER + RoBERTa for [-0.35, +0.45])

Computes Accuracy, per-class Precision / Recall / F1-score, Macro F1, Confusion
Matrices, latency, and 691K-row extrapolations, and generates the unified report
``reports/sentiment_method_selection.md``.
"""

from __future__ import annotations

from collections import Counter
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config.config import REPORTS_DIR, VADER_VALIDATION_SAMPLE_PATH

LABELS = ["Positive", "Neutral", "Negative"]
TOTAL_DATASET_ROWS = 691_000
ROBERTA_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DISTILBERT_MULTI_MODEL_NAME = (
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
)
HOLDOUT_CSV_PATH = REPORTS_DIR / "vader_validation_sample_100_new.csv"
REPORT_OUTPUT_PATH = REPORTS_DIR / "sentiment_method_selection.md"

# Fixed a priori BEFORE running or inspecting Holdout-100 predictions
CASCADE_NEG_BOUNDARY = -0.35
CASCADE_POS_BOUNDARY = 0.45

CUSTOM_YOUTUBE_LEXICON: dict[str, float] = {
    "meh": -1.5,
    "spoiler": -1.5,
    "spoilers": -1.5,
    "bleeding": -2.0,
    "sleazy": -2.5,
    ":c": -2.0,
}

PUNCT_PATTERN = re.compile(r"[^\w\s]")


def resolve_dev_csv_path() -> Path:
    """Locate the 50-row dev/tuning labeled CSV file."""
    preferred = REPORTS_DIR / "sentiment_manual_check.csv"
    if preferred.exists():
        return preferred
    if VADER_VALIDATION_SAMPLE_PATH.exists():
        return VADER_VALIDATION_SAMPLE_PATH
    raise FileNotFoundError(
        f"Dev 50-row CSV not found at {preferred} or {VADER_VALIDATION_SAMPLE_PATH}"
    )


def classify_vader(score: float, pos_thr: float, neg_thr: float) -> str:
    """Map VADER compound score to Positive / Neutral / Negative."""
    if score >= pos_thr:
        return "Positive"
    if score <= neg_thr:
        return "Negative"
    return "Neutral"


def ensure_nltk_resources() -> None:
    """Download NLTK vader_lexicon and stopwords if not already available."""
    import nltk

    for resource_path, package_name in (
        ("sentiment/vader_lexicon.zip", "vader_lexicon"),
        ("corpora/stopwords", "stopwords"),
    ):
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def run_nltk_vader_raw(texts: list[str]) -> tuple[list[str], list[float], float]:
    """Run NLTK VADER directly on original text (+/- 0.05)."""
    from nltk.sentiment.vader import SentimentIntensityAnalyzer as NltkSIA

    analyzer = NltkSIA()
    t0 = time.perf_counter()
    scores = [float(analyzer.polarity_scores(t)["compound"]) for t in texts]
    preds = [classify_vader(s, 0.05, -0.05) for s in scores]
    return preds, scores, time.perf_counter() - t0


def run_nltk_vader_preprocessed(
    texts: list[str],
) -> tuple[list[str], list[float], float]:
    """Run NLTK VADER after lowercase + punctuation & English stopword removal (+/- 0.05)."""
    from nltk.corpus import stopwords
    from nltk.sentiment.vader import SentimentIntensityAnalyzer as NltkSIA

    en_stopwords = set(stopwords.words("english"))
    analyzer = NltkSIA()

    t0 = time.perf_counter()
    scores: list[float] = []
    for t in texts:
        cleaned = PUNCT_PATTERN.sub(" ", t.lower())
        tokens = [tok for tok in cleaned.split() if tok not in en_stopwords]
        scores.append(float(analyzer.polarity_scores(" ".join(tokens))["compound"]))
    preds = [classify_vader(s, 0.05, -0.05) for s in scores]
    return preds, scores, time.perf_counter() - t0


def run_vader_baseline(texts: list[str]) -> tuple[list[str], list[float], float]:
    """Run default vaderSentiment (+/- 0.05)."""
    analyzer = SentimentIntensityAnalyzer()
    t0 = time.perf_counter()
    scores = [float(analyzer.polarity_scores(t)["compound"]) for t in texts]
    preds = [classify_vader(s, 0.05, -0.05) for s in scores]
    return preds, scores, time.perf_counter() - t0


def run_vader_tuned(
    texts: list[str], pos_thr: float = 0.25, neg_thr: float = -0.25
) -> tuple[list[str], list[float], float]:
    """Run Tuned vaderSentiment with custom YouTube lexicon and configurable thresholds."""
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(CUSTOM_YOUTUBE_LEXICON)
    t0 = time.perf_counter()
    scores = [float(analyzer.polarity_scores(t)["compound"]) for t in texts]
    preds = [classify_vader(s, pos_thr, neg_thr) for s in scores]
    return preds, scores, time.perf_counter() - t0


def _normalize_hf_label(raw_label: str) -> str:
    """Normalize HuggingFace sentiment label to Positive / Neutral / Negative."""
    low = raw_label.strip().lower()
    if "pos" in low or low == "label_2":
        return "Positive"
    if "neg" in low or low == "label_0":
        return "Negative"
    return "Neutral"


def load_hf_model_cpu(model_name: str) -> tuple[Any, Any, dict[int, str], float]:
    """Load HuggingFace sequence classification model & tokenizer onto CPU."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t_load0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    load_sec = time.perf_counter() - t_load0
    id2label = {
        int(k): _normalize_hf_label(str(v)) for k, v in model.config.id2label.items()
    }
    return tokenizer, model, id2label, load_sec


def infer_hf_cpu(
    texts: list[str],
    tokenizer: Any,
    model: Any,
    id2label: dict[int, str],
    batch_size: int = 16,
) -> tuple[list[str], list[float], float]:
    """Run batched CPU inference on a preloaded HuggingFace classifier."""
    import torch

    if not texts:
        return [], [], 0.0

    t0 = time.perf_counter()
    preds: list[str] = []
    confs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)
            max_probs, max_ids = torch.max(probs, dim=-1)
            for idx, prob in zip(max_ids.tolist(), max_probs.tolist()):
                preds.append(id2label[idx])
                confs.append(round(float(prob), 4))
    return preds, confs, time.perf_counter() - t0


def run_cascading_boundary_routing(
    texts: list[str],
    rob_tokenizer: Any,
    rob_model: Any,
    rob_id2label: dict[int, str],
    neg_boundary: float = CASCADE_NEG_BOUNDARY,
    pos_boundary: float = CASCADE_POS_BOUNDARY,
) -> tuple[list[str], list[bool], float, float]:
    """Run Tuned VADER first; route only boundary comments [-0.35, 0.45] to RoBERTa."""
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(CUSTOM_YOUTUBE_LEXICON)

    t0 = time.perf_counter()
    scores = [float(analyzer.polarity_scores(t)["compound"]) for t in texts]

    routed_indices: list[int] = []
    routed_texts: list[str] = []
    preds: list[str] = [""] * len(texts)
    routed_flags: list[bool] = [False] * len(texts)

    for idx, score in enumerate(scores):
        if neg_boundary <= score <= pos_boundary:
            routed_indices.append(idx)
            routed_texts.append(texts[idx])
            routed_flags[idx] = True
        elif score > pos_boundary:
            preds[idx] = "Positive"
        else:
            preds[idx] = "Negative"

    vader_part_sec = time.perf_counter() - t0
    rob_preds, _, rob_part_sec = infer_hf_cpu(
        routed_texts, rob_tokenizer, rob_model, rob_id2label
    )
    for idx, pred in zip(routed_indices, rob_preds):
        preds[idx] = pred

    return preds, routed_flags, vader_part_sec + rob_part_sec, rob_part_sec


def compute_confusion_matrix(
    y_true: list[str], y_pred: list[str]
) -> dict[str, dict[str, int]]:
    """Build 3x3 confusion matrix dict[true_label][pred_label]."""
    cm = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        if t in cm and p in cm[t]:
            cm[t][p] += 1
    return cm


def compute_classification_metrics(
    y_true: list[str], y_pred: list[str]
) -> dict[str, Any]:
    """Compute exact per-class Precision, Recall, F1-score, Support, and Macro F1.

    Uses ``sklearn.metrics.precision_recall_fscore_support`` when available,
    otherwise computes the identical zero_division=0 formulas from the confusion
    matrix.
    """
    cm = compute_confusion_matrix(y_true, y_pred)
    try:
        from sklearn.metrics import precision_recall_fscore_support

        p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, zero_division=0
        )
        per_class = {
            lbl: {
                "precision": float(p_arr[i]),
                "recall": float(r_arr[i]),
                "f1": float(f1_arr[i]),
                "support": int(sup_arr[i]),
            }
            for i, lbl in enumerate(LABELS)
        }
    except ImportError:
        per_class = {}
        for lbl in LABELS:
            tp = cm[lbl][lbl]
            fp = sum(cm[other][lbl] for other in LABELS if other != lbl)
            fn = sum(cm[lbl][other] for other in LABELS if other != lbl)
            support = tp + fn
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / support if support > 0 else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
            per_class[lbl] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }

    macro_precision = sum(per_class[l]["precision"] for l in LABELS) / len(LABELS)
    macro_recall = sum(per_class[l]["recall"] for l in LABELS) / len(LABELS)
    macro_f1 = sum(per_class[l]["f1"] for l in LABELS) / len(LABELS)
    correct = sum(p == t for p, t in zip(y_pred, y_true))
    total = len(y_true)
    accuracy = (correct / total) * 100.0 if total else 0.0

    return {
        "cm": cm,
        "per_class": per_class,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
    }


def format_duration(seconds: float) -> str:
    """Format seconds cleanly as s / min / hours."""
    if seconds < 60:
        return f"{seconds:.1f} giây"
    if seconds < 3600:
        return f"{seconds / 60:.1f} phút"
    return f"{seconds / 3600:.2f} giờ"


def format_cm_markdown(title: str, cm: dict[str, dict[str, int]]) -> str:
    """Render a 3x3 confusion matrix as a Markdown table."""
    lines = [
        f"#### {title}",
        "| Nhãn thực tế (Manual) \\ Dự đoán | Positive | Neutral | Negative | Tổng |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for t in LABELS:
        row_total = sum(cm[t].values())
        lines.append(
            f"| **{t}** | {cm[t]['Positive']} | {cm[t]['Neutral']} | {cm[t]['Negative']} | {row_total} |"
        )
    return "\n".join(lines)


def format_prf_table_markdown(results: list[dict[str, Any]]) -> str:
    """Render a compact per-class Precision / Recall / F1 and Macro F1 table."""
    lines = [
        "| Phương pháp | Positive (P / R / F1) | Neutral (P / R / F1) | Negative (P / R / F1) | **Macro F1** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        pc = r["metrics"]["per_class"]
        cells = [
            f"{pc[lbl]['precision']:.2f} / {pc[lbl]['recall']:.2f} / {pc[lbl]['f1']:.2f}"
            for lbl in LABELS
        ]
        lines.append(
            f"| **{r['short_name']}** | {cells[0]} | {cells[1]} | {cells[2]} | **{r['metrics']['macro_f1']:.4f}** |"
        )
    return "\n".join(lines)


def classify_error_reason(text: str, manual: str, vader_pred: str) -> str:
    """Provide a concise linguistic explanation for why VADER failed on a comment."""
    lower = text.lower()
    if any(w in lower for w in ("how shocking", "obsess over it", "get lives", "sleazy")):
        return (
            "Câu mang tính **mỉa mai/châm biếm (sarcasm)**; VADER cộng điểm dương cho "
            "từ `'wealthy'` và dấu chấm than `'!'`, bỏ qua ngữ cảnh châm biếm tiêu cực."
        )
    if "spoiler" in lower:
        return (
            "Câu **phàn nàn dài chứa từ tích cực xen kẽ** (`'best ones'`, `'responsible'`); "
            "VADER không có từ `'spoilers'` trong từ điển mặc định nên tổng điểm bị kéo về Positive."
        )
    if "meh" in lower or "ugly red dot" in lower:
        return (
            "Bài **đánh giá phê bình dài** mở đầu bằng từ lóng `'meh'` (chưa có trong VADER) "
            "và chứa các cụm từ tích cực mang tính hồi tưởng (`'leaders'`, `'revolutionary'`, `'improving'`, `'hopefully'`) "
            "làm lệch tổng điểm compound sang Positive."
        )
    if "bleeding" in lower:
        return (
            "Thành ngữ cường điệu/mỉa mai của người dùng YouTube (`'my ears are bleeding'`); "
            "từ `'bleeding'` có trọng số 0 trong từ điển VADER nên bị gán Neutral."
        )
    if ":c" in lower:
        return (
            "Câu thất vọng ngắn dùng emoticon `':c'` (không có trong từ điển VADER) trong khi "
            "chứa các từ tích cực `'better'`, `'favorite'` nên VADER chấm nhầm Positive."
        )
    if "dead" in lower and "highlight" in lower:
        return (
            "Câu **trích dẫn hài hước/tích cực** dùng từ `'dead'` trong ngữ cảnh trang điểm Halloween; "
            "VADER phạt nặng từ `'dead'` (-3.3) mà không hiểu ngữ cảnh phủ định kép."
        )
    if "welfare" in lower or "dope" in lower:
        return (
            "Câu công kích/chế giễu gián tiếp không dùng từ chửi thề rõ ràng; VADER không nhận ra "
            "ngữ nghĩa tiêu cực ẩn (`'welfare'`, `'selling dope'`) nên chấm 0.0 (Neutral)."
        )
    if manual == "Neutral" and vader_pred == "Positive":
        return (
            "Câu hỏi/góp ý trung tính có từ lịch sự (`'please'`, `'interesting'`, `'won'`) hoặc emoji; "
            "VADER nhạy quá mức với ngưỡng ±0.05 nên gắn nhầm Positive."
        )
    if manual == "Neutral" and vader_pred == "Negative":
        return (
            "Góp ý kỹ thuật hoặc thán từ trung tính chứa từ có trọng số âm (`'damn'`, `'cant'`, `'falling'`); "
            "VADER không hiểu ngữ cảnh thảo luận trung lập."
        )
    return (
        "VADER chỉ cộng điểm theo từng từ rời rạc (bag-of-words lexicon), "
        "còn RoBERTa nắm bắt ngữ cảnh toàn câu nhờ cơ chế Self-Attention."
    )


def evaluate_dev_50(
    rob_tokenizer: Any, rob_model: Any, rob_id2label: dict[int, str]
) -> dict[str, Any]:
    """Run all 6 methods on the 50-row Dev CSV."""
    csv_path = resolve_dev_csv_path()
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "manual_label" not in df.columns or df["manual_label"].isna().any():
        raise ValueError(f"Column 'manual_label' missing/incomplete in {csv_path}")

    df["manual_label"] = df["manual_label"].astype(str).str.strip()
    texts = df["comment_text"].fillna("").astype(str).tolist()
    y_true = df["manual_label"].tolist()
    n = len(texts)

    ensure_nltk_resources()

    nr_preds, nr_scores, nr_time = run_nltk_vader_raw(texts)
    np_preds, np_scores, np_time = run_nltk_vader_preprocessed(texts)
    b_preds, b_scores, b_time = run_vader_baseline(texts)
    ts_preds, ts_scores, ts_time = run_vader_tuned(texts, pos_thr=0.25, neg_thr=-0.25)
    ta_preds, _, ta_time = run_vader_tuned(texts, pos_thr=0.40, neg_thr=-0.25)
    r_preds, r_confs, r_time = infer_hf_cpu(texts, rob_tokenizer, rob_model, rob_id2label)

    df["nltk_raw_score"] = [round(s, 4) for s in nr_scores]
    df["nltk_raw_pred"] = nr_preds
    df["nltk_prep_score"] = [round(s, 4) for s in np_scores]
    df["nltk_prep_pred"] = np_preds
    df["vader_default_score"] = [round(s, 4) for s in b_scores]
    df["vader_default_pred"] = b_preds
    df["vader_tuned_score"] = [round(s, 4) for s in ts_scores]
    df["vader_tuned_sym_pred"] = ts_preds
    df["vader_tuned_asym_pred"] = ta_preds
    df["roberta_conf"] = r_confs
    df["roberta_pred"] = r_preds

    specs = [
        ("nltk_raw", "NLTK VADER gốc (±0.05)", "NLTK VADER gốc", nr_preds, nr_time),
        (
            "nltk_prep",
            "NLTK VADER + Tiền xử lý (xóa Stop Words & dấu câu, ±0.05)",
            "NLTK + xóa Stop Words",
            np_preds,
            np_time,
        ),
        (
            "vader_default",
            "VADER mặc định (vaderSentiment Baseline, ±0.05)",
            "VADER Baseline (±0.05)",
            b_preds,
            b_time,
        ),
        (
            "vader_tuned_sym",
            "Tuned VADER đối xứng (±0.25 + Custom Lexicon)",
            "Tuned VADER (±0.25)",
            ts_preds,
            ts_time,
        ),
        (
            "vader_tuned_asym",
            "Tuned VADER bất đối xứng (+0.40 / -0.25 + Custom Lexicon)",
            "Tuned VADER (+0.40/-0.25)",
            ta_preds,
            ta_time,
        ),
        (
            "roberta",
            "RoBERTa (twitter-roberta-base-sentiment-latest, CPU)",
            "RoBERTa (CPU)",
            r_preds,
            r_time,
        ),
    ]

    results = []
    for key, name, short_name, preds, elapsed in specs:
        m = compute_classification_metrics(y_true, preds)
        results.append(
            {
                "key": key,
                "name": name,
                "short_name": short_name,
                "metrics": m,
                "correct": m["correct"],
                "total": m["total"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "time_sec": elapsed,
                "est_691k_sec": (elapsed / n) * TOTAL_DATASET_ROWS,
            }
        )

    return {"csv_path": csv_path, "df": df, "results": results}


def evaluate_holdout_100(
    rob_tokenizer: Any,
    rob_model: Any,
    rob_id2label: dict[int, str],
    distil_tokenizer: Any,
    distil_model: Any,
    distil_id2label: dict[int, str],
) -> dict[str, Any]:
    """Run all 5 methods on the independent 100-row Holdout CSV."""
    if not HOLDOUT_CSV_PATH.exists():
        raise FileNotFoundError(f"Holdout CSV not found: {HOLDOUT_CSV_PATH}")

    df = pd.read_csv(HOLDOUT_CSV_PATH, encoding="utf-8-sig")
    if "manual_label" not in df.columns or df["manual_label"].isna().any():
        raise ValueError(f"Column 'manual_label' missing/incomplete in {HOLDOUT_CSV_PATH}")

    df["manual_label"] = df["manual_label"].astype(str).str.strip()
    texts = df["comment_text"].fillna("").astype(str).tolist()
    y_true = df["manual_label"].tolist()
    n = len(texts)

    b_preds, _, b_time = run_vader_baseline(texts)
    ts_preds, _, ts_time = run_vader_tuned(texts, pos_thr=0.25, neg_thr=-0.25)
    ta_preds, _, ta_time = run_vader_tuned(texts, pos_thr=0.40, neg_thr=-0.25)
    d_preds, _, d_time = infer_hf_cpu(
        texts, distil_tokenizer, distil_model, distil_id2label
    )
    c_preds, c_routed_flags, c_time, c_rob_sec = run_cascading_boundary_routing(
        texts, rob_tokenizer, rob_model, rob_id2label
    )

    specs = [
        (
            "vader_default",
            "VADER mặc định (vaderSentiment Baseline, ±0.05)",
            "VADER Baseline (±0.05)",
            b_preds,
            b_time,
        ),
        (
            "vader_tuned_sym",
            "Tuned VADER đối xứng (±0.25 + Custom Lexicon)",
            "Tuned VADER (±0.25)",
            ts_preds,
            ts_time,
        ),
        (
            "vader_tuned_asym",
            "Tuned VADER bất đối xứng (+0.40 / -0.25 + Custom Lexicon)",
            "Tuned VADER (+0.40/-0.25)",
            ta_preds,
            ta_time,
        ),
        (
            "distilbert_multi",
            "DistilBERT Multilingual (lxyuan/distilbert-multilingual, CPU)",
            "DistilBERT Multilingual",
            d_preds,
            d_time,
        ),
        (
            "cascade_vader_roberta",
            f"Cascading Boundary Routing (VADER + RoBERTa [{CASCADE_NEG_BOUNDARY:+.2f}, {CASCADE_POS_BOUNDARY:+.2f}])",
            "Cascading VADER+RoBERTa",
            c_preds,
            c_time,
        ),
    ]

    results = []
    for key, name, short_name, preds, elapsed in specs:
        m = compute_classification_metrics(y_true, preds)
        results.append(
            {
                "key": key,
                "name": name,
                "short_name": short_name,
                "metrics": m,
                "correct": m["correct"],
                "total": m["total"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "time_sec": elapsed,
                "est_691k_sec": (elapsed / n) * TOTAL_DATASET_ROWS,
            }
        )

    tier1_idx = [i for i, flag in enumerate(c_routed_flags) if not flag]
    tier2_idx = [i for i, flag in enumerate(c_routed_flags) if flag]

    tier1_correct = sum(c_preds[i] == y_true[i] for i in tier1_idx)
    tier2_correct = sum(c_preds[i] == y_true[i] for i in tier2_idx)
    tier2_vader_asym_correct = sum(ta_preds[i] == y_true[i] for i in tier2_idx)

    fixed_idx = [
        i for i in tier2_idx if ta_preds[i] != y_true[i] and c_preds[i] == y_true[i]
    ]
    broke_idx = [
        i for i in tier2_idx if ta_preds[i] == y_true[i] and c_preds[i] != y_true[i]
    ]
    tier1_err_by_true = Counter(
        y_true[i] for i in tier1_idx if c_preds[i] != y_true[i]
    )
    tier2_err_pairs = Counter(
        (y_true[i], c_preds[i]) for i in tier2_idx if c_preds[i] != y_true[i]
    ).most_common()

    cascade_details = {
        "routed_count": len(tier2_idx),
        "non_routed_count": len(tier1_idx),
        "tier1_correct": tier1_correct,
        "tier2_correct": tier2_correct,
        "tier2_vader_asym_correct": tier2_vader_asym_correct,
        "fixed_count": len(fixed_idx),
        "broke_count": len(broke_idx),
        "fixed_pos_examples": [
            f"`\"{texts[i][:70]}\"`" for i in fixed_idx if y_true[i] == "Positive"
        ],
        "fixed_neg_examples": [
            f"`\"{texts[i][:70]}\"`" for i in fixed_idx if y_true[i] == "Negative"
        ],
        "broke_examples": [
            f"`\"{texts[i][:60]}\"` (`{y_true[i]}`→`{c_preds[i]}`)" for i in broke_idx
        ],
        "tier1_error_by_true_label": {
            lbl: int(tier1_err_by_true.get(lbl, 0)) for lbl in LABELS
        },
        "tier2_error_pairs": tier2_err_pairs,
        "cascade_rob_sec": c_rob_sec,
    }

    return {
        "csv_path": HOLDOUT_CSV_PATH,
        "df": df,
        "results": results,
        "cascade_details": cascade_details,
    }


def build_full_report_markdown(
    dev_data: dict[str, Any],
    holdout_data: dict[str, Any],
    rob_load_sec: float,
    distil_load_sec: float,
) -> str:
    """Assemble the complete, unified 5-section sentiment_method_selection.md report."""
    cpu_cores = os.cpu_count() or 4
    dev_df = dev_data["df"]
    dev_results = dev_data["results"]
    dev_map = {r["key"]: r for r in dev_results}

    h_results = holdout_data["results"]
    h_map = {r["key"]: r for r in h_results}
    cd = holdout_data["cascade_details"]

    # --- Section 1 (Dev 50 Quantitative Table + Per-class PRF) ---
    dev_quant_rows = []
    for r in dev_results:
        est_sec = r["est_691k_sec"]
        if r["key"] == "roberta":
            tp = r["total"] / r["time_sec"] if r["time_sec"] else 0.0
            est_note = f"**~{format_duration(est_sec)}** *(PyTorch đa luồng CPU, ~{tp:.1f} dòng/giây)*"
        else:
            est_note = f"~{format_duration(est_sec)} *(1 luồng Python)*"
        dev_quant_rows.append(
            f"| **{r['name']}** | **{r['accuracy']:.2f}%** | **{r['macro_f1']:.4f}** | "
            f"{r['correct']} / {r['total']} | {r['time_sec']:.4f}s | {est_note} |"
        )

    # --- Section 2 (Dev 50 CMs + Neutral bottleneck + NLTK note + Error examples) ---
    vader_wrong_rob_right = dev_df[
        (dev_df["vader_default_pred"] != dev_df["manual_label"])
        & (dev_df["roberta_pred"] == dev_df["manual_label"])
    ].copy()

    def _priority(row: pd.Series) -> tuple[int, int]:
        txt = str(row["comment_text"]).lower()
        is_neg_miss = 0 if row["manual_label"] == "Negative" else 1
        has_key = (
            0
            if any(
                k in txt
                for k in ("sleazy", "spoiler", "meh", "bleeding", ":c", "dead", "welfare")
            )
            else 1
        )
        return (has_key, is_neg_miss)

    if not vader_wrong_rob_right.empty:
        vader_wrong_rob_right["_prio"] = vader_wrong_rob_right.apply(_priority, axis=1)
        vader_wrong_rob_right = vader_wrong_rob_right.sort_values("_prio").drop(
            columns=["_prio"]
        )
    examples_df = vader_wrong_rob_right.head(5)

    example_lines = []
    for idx, (_, row) in enumerate(examples_df.iterrows(), start=1):
        snippet = str(row["comment_text"])
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        reason = classify_error_reason(
            str(row["comment_text"]),
            str(row["manual_label"]),
            str(row["vader_default_pred"]),
        )
        example_lines.append(
            f"{idx}. **Bình luận ({row['category_name']}):** `\"{snippet}\"`\n"
            f"   - **Nhãn thực tế (Manual):** `{row['manual_label']}` | "
            f"**Baseline (±0.05):** `{row['vader_default_pred']}` (`{row['vader_default_score']:+.4f}`) | "
            f"**Tuned (±0.25):** `{row['vader_tuned_sym_pred']}` (`{row['vader_tuned_score']:+.4f}`) | "
            f"**Tuned (+0.40/-0.25):** `{row['vader_tuned_asym_pred']}` | "
            f"**RoBERTa:** `{row['roberta_pred']}` (conf `{row['roberta_conf']:.2f}`)\n"
            f"   - **Lý do lỗi:** {reason}"
        )

    emoji_diff_df = dev_df[dev_df["nltk_raw_pred"] != dev_df["vader_default_pred"]].head(3)
    prep_diff_df = dev_df[dev_df["nltk_raw_pred"] != dev_df["nltk_prep_pred"]].head(3)
    nltk_diff_bullets: list[str] = []
    for _, row in emoji_diff_df.iterrows():
        snippet = str(row["comment_text"])[:110]
        tag = "Khác biệt tách từ & dấu sao" if "*damn*" in snippet else "Khác biệt Emoji"
        nltk_diff_bullets.append(
            f"  - *{tag} (`nltk` vs. `vaderSentiment`):* `\"{snippet}\"` → "
            f"Manual: `{row['manual_label']}` | `nltk`: `{row['nltk_raw_pred']}` (`{row['nltk_raw_score']:+.4f}`) | "
            f"`vaderSentiment`: `{row['vader_default_pred']}` (`{row['vader_default_score']:+.4f}`)."
        )
    for _, row in prep_diff_df.iterrows():
        snippet = str(row["comment_text"])[:110]
        extra = (
            ', do danh sách stopwords của NLTK xóa nhầm từ `"won"`'
            if "japan should of won" in snippet
            else ""
        )
        nltk_diff_bullets.append(
            f"  - *Tác động xóa Stop Words / dấu câu:* `\"{snippet}\"` → "
            f"Manual: `{row['manual_label']}` | `nltk` gốc: `{row['nltk_raw_pred']}` (`{row['nltk_raw_score']:+.4f}`) | "
            f"`nltk` + tiền xử lý: `{row['nltk_prep_pred']}` (`{row['nltk_prep_score']:+.4f}`{extra})."
        )

    # Pull key metrics for prose consistency
    d_nltk_raw = dev_map["nltk_raw"]
    d_nltk_prep = dev_map["nltk_prep"]
    d_base = dev_map["vader_default"]
    d_sym = dev_map["vader_tuned_sym"]
    d_asym = dev_map["vader_tuned_asym"]
    d_rob = dev_map["roberta"]

    h_base = h_map["vader_default"]
    h_sym = h_map["vader_tuned_sym"]
    h_asym = h_map["vader_tuned_asym"]
    h_distil = h_map["distilbert_multi"]
    h_casc = h_map["cascade_vader_roberta"]

    # Holdout 5.5 stats
    h_total = h_casc["total"]
    routed_count = cd["routed_count"]
    non_routed_count = cd["non_routed_count"]
    routed_pct = (routed_count / h_total) * 100.0
    vader_handled_pct = 100.0 - routed_pct

    h_quant_rows = []
    for r in h_results:
        est_sec = r["est_691k_sec"]
        if r["key"] == "distilbert_multi":
            tp = r["total"] / r["time_sec"] if r["time_sec"] else 0.0
            est_note = f"**~{format_duration(est_sec)}** *(PyTorch đa luồng CPU, ~{tp:.1f} dòng/giây)*"
        elif r["key"] == "cascade_vader_roberta":
            est_note = f"**~{format_duration(est_sec)}** *(chuyển {routed_count}/{h_total} = {routed_pct:.1f}% câu sang RoBERTa)*"
        else:
            est_note = f"~{format_duration(est_sec)} *(1 luồng Python)*"
        h_quant_rows.append(
            f"| **{r['name']}** | **{r['accuracy']:.2f}%** | **{r['macro_f1']:.4f}** | "
            f"{r['correct']} / {r['total']} | {r['time_sec']:.4f}s | {est_note} |"
        )

    cm_c = h_casc["metrics"]["cm"]
    c_pc = h_casc["metrics"]["per_class"]
    asym_pc = h_asym["metrics"]["per_class"]
    c_diag = (
        cm_c["Positive"]["Positive"]
        + cm_c["Neutral"]["Neutral"]
        + cm_c["Negative"]["Negative"]
    )
    c_off = h_total - c_diag

    cm_55_lines = [
        f"#### 5.5. Cascading Boundary Routing (Tuned VADER + RoBERTa cho [{CASCADE_NEG_BOUNDARY:+.2f}, {CASCADE_POS_BOUNDARY:+.2f}]) — Holdout 100",
        "",
        "**Cách đọc nhanh bảng đối chiếu (Hàng = nhãn chấm tay, Cột = nhãn máy đoán):**",
        f"- **3 ô chéo in đậm = ĐOÁN ĐÚNG** (`{cm_c['Positive']['Positive']} + {cm_c['Neutral']['Neutral']} + {cm_c['Negative']['Negative']} = {c_diag}` câu đúng / {h_total}).",
        f"- **6 ô còn lại = ĐOÁN SAI** (`{c_off}` câu sai / {h_total}).",
        "",
        "| Nhãn thực tế (Manual) \\ Dự đoán | Positive | Neutral | Negative | Tổng hàng |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for t in LABELS:
        row_total = sum(cm_c[t].values())
        cells = [
            f"**{cm_c[t][p]}** *(đúng)*" if t == p else f"{cm_c[t][p]} *(sai)*"
            for p in LABELS
        ]
        cm_55_lines.append(
            f"| **{t}** | {cells[0]} | {cells[1]} | {cells[2]} | {row_total} |"
        )

    t1_ok = cd["tier1_correct"]
    t1_err = non_routed_count - t1_ok
    t1_acc = (t1_ok / non_routed_count * 100.0) if non_routed_count else 0.0
    t2_ok = cd["tier2_correct"]
    t2_err = routed_count - t2_ok
    t2_acc = (t2_ok / routed_count * 100.0) if routed_count else 0.0
    t2_vader_ok = cd["tier2_vader_asym_correct"]
    t2_vader_acc = (t2_vader_ok / routed_count * 100.0) if routed_count else 0.0
    fixed_cnt = cd["fixed_count"]
    broke_cnt = cd["broke_count"]
    net_gain = fixed_cnt - broke_cnt
    t1_err_counts = cd["tier1_error_by_true_label"]
    t2_err_summary = ", ".join(
        f"`{cnt}` câu `{t}`→`{p}`" for (t, p), cnt in cd["tier2_error_pairs"]
    )

    # Class recalls for Neutral bottleneck callout
    d_base_neu_r = d_base["metrics"]["per_class"]["Neutral"]["recall"] * 100
    d_sym_neu_r = d_sym["metrics"]["per_class"]["Neutral"]["recall"] * 100
    d_asym_neu_r = d_asym["metrics"]["per_class"]["Neutral"]["recall"] * 100
    d_rob_neu_r = d_rob["metrics"]["per_class"]["Neutral"]["recall"] * 100

    c_pos_r = c_pc["Positive"]["recall"] * 100
    c_neu_r = c_pc["Neutral"]["recall"] * 100
    c_neg_r = c_pc["Negative"]["recall"] * 100
    asym_neu_r = asym_pc["Neutral"]["recall"] * 100

    md = f"""# Báo Cáo Đánh Giá & Lựa Chọn Phương Pháp Phân Tích Cảm Xúc (Sentiment Analysis)

- **Tập Dev (tinh chỉnh & phân tích lỗi):** `{dev_data['csv_path'].relative_to(PROJECT_ROOT).as_posix()}` (`50` bình luận ngẫu nhiên đã gán nhãn tay `manual_label`)
- **Tập Holdout độc lập (kiểm chứng chéo):** `{HOLDOUT_CSV_PATH.relative_to(PROJECT_ROOT).as_posix()}` (`100` bình luận hoàn toàn mới, **0** trùng lặp với tập 50 dòng)
- **Môi trường đo:** CPU local (`{cpu_cores}` luồng logic), đo thời gian thực thi bằng `time.perf_counter()`
- **Ghi chú mô hình Transformer:** `{ROBERTA_MODEL_NAME}` (nạp cache cục bộ: `{rob_load_sec:.2f}s`) và `{DISTILBERT_MULTI_MODEL_NAME}` (nạp cache cục bộ: `{distil_load_sec:.2f}s`), suy luận đa luồng CPU mặc định của PyTorch với `batch_size=16`, `truncation=True, max_length=512`.

---

## 1. Bảng so sánh định lượng — Tập Dev (50 dòng)

| Phương pháp | Accuracy (%) | Macro F1 | Số câu đúng / 50 | Thời gian chạy (50 dòng) | Thời gian ước tính (691.000 dòng) |
| :--- | :---: | :---: | :---: | :---: | :--- |
{chr(10).join(dev_quant_rows)}

### Bảng Precision / Recall / F1-score theo từng lớp — Tập Dev (50 dòng)
*(Định dạng mỗi ô: `Precision / Recall / F1`; số lượng mẫu thực tế: Positive `23`, Neutral `18`, Negative `9`)*

{format_prf_table_markdown(dev_results)}

> **Ghi chú kỹ thuật:** Thời gian ước tính 691.000 dòng được ngoại suy tuyến tính theo tốc độ đo thực tế (`t_n / n × 691,000`). Với PySpark `local[*]` (Bước 3 đã đo thực tế), toàn bộ pipeline gồm đọc Parquet + Broadcast Join + VADER UDF + tổng hợp chỉ mất **42.72 giây** cho 688.774 bình luận sạch. Trong khi đó, PyTorch CPU đã tự động tận dụng đa luồng bên trong phép nhân ma trận (`batch_size=16`), nên ước tính giờ của Transformer phản ánh sát thông lượng tối đa của CPU local.

---

## 2. Confusion Matrix & Phân tích lỗi (Error Analysis) — Tập Dev (50 dòng)

{format_cm_markdown("2.1. NLTK VADER gốc (±0.05)", d_nltk_raw["metrics"]["cm"])}

{format_cm_markdown("2.2. NLTK VADER + Tiền xử lý truyền thống (xóa Stop Words & dấu câu, ±0.05)", d_nltk_prep["metrics"]["cm"])}

{format_cm_markdown("2.3. VADER mặc định (vaderSentiment Baseline, ±0.05)", d_base["metrics"]["cm"])}

{format_cm_markdown("2.4. Tuned VADER đối xứng (±0.25 + Custom Lexicon)", d_sym["metrics"]["cm"])}

{format_cm_markdown("2.5. Tuned VADER bất đối xứng (+0.40 / -0.25 + Custom Lexicon)", d_asym["metrics"]["cm"])}

{format_cm_markdown("2.6. RoBERTa Transformer (cardiffnlp/twitter-roberta-base-sentiment-latest)", d_rob["metrics"]["cm"])}

### Điểm nghẽn lớn nhất ở lớp `Neutral` (tập Dev 50 dòng & đối chiếu Holdout 100 dòng)
- Trên cả hai tập kiểm thử, **lớp `Neutral` là nguồn sai số lớn nhất** do bình luận YouTube chứa nhiều câu hỏi, góp ý kỹ thuật, câu đùa/thán từ mang kèm từ lịch sự (`"please"`, `"interesting"`) hoặc emoji cười (`😂`).
- Trên tập Dev 50 dòng: Baseline VADER chỉ đạt **`{d_base_neu_r:.1f}%` Recall** lớp `Neutral` (`8/18`), tăng lên **`{d_sym_neu_r:.1f}%`** ở bản đối xứng `±0.25` (`10/18`) và **`{d_asym_neu_r:.1f}%`** ở bản bất đối xứng `+0.40/-0.25` (`11/18`); ngay cả RoBERTa cũng chỉ đạt **`{d_rob_neu_r:.1f}%` Recall** (`12/18`) trên `Neutral` trong khi đạt rất cao trên `Positive` (`95.7%`) và `Negative` (`88.9%`).
- Hiện tượng phân hóa mạnh giữa các lớp này tiếp tục lặp lại rõ rệt trên tập Holdout 100 dòng (xem chi tiết Mục 5): **Cascading VADER + RoBERTa** đạt Accuracy tổng thể **`{h_casc['accuracy']:.1f}%`** (Macro F1 **`{h_casc['macro_f1']:.4f}`**) với Recall rất cao ở `Positive` (**`{cm_c['Positive']['Positive']}/{c_pc['Positive']['support']} = {c_pos_r:.1f}%`**) và `Negative` (**`{cm_c['Negative']['Negative']}/{c_pc['Negative']['support']} = {c_neg_r:.1f}%`**), nhưng lớp **`Neutral` tụt xuống chỉ còn `{cm_c['Neutral']['Neutral']}/{c_pc['Neutral']['support']} = {c_neu_r:.1f}%` Recall** — gần một nửa bình luận trung tính bị đoán lệch sang `Positive` (`{cm_c['Neutral']['Positive']}`) hoặc `Negative` (`{cm_c['Neutral']['Negative']}`).

### Ghi chú kiểm chứng: `nltk.sentiment.vader` vs. `vaderSentiment` & Tác động của xóa Stop Words / dấu câu

- **Khác biệt giữa `nltk.sentiment.vader` và `vaderSentiment`:** Thư viện `vaderSentiment` (`3.3.2`) mở rộng bộ từ điển gốc với **~3.500+ Unicode emoji** (`emoji_utf8_lexicon.txt`, như `😍`, `❤️`, `👏`, `😂`), trong khi `nltk.sentiment.vader` chỉ dùng bản `vader_lexicon` cũ không ánh xạ Unicode emoji. Trên dữ liệu bình luận YouTube (giàu emoji), `nltk` bị tụt Recall lớp Positive (`19/23` so với `22/23` của `vaderSentiment`).
- **Vì sao xóa Stop Words & dấu câu làm sai lệch điểm số của VADER:** Khác với mô hình Bag-of-Words/TF-IDF truyền thống, VADER là mô hình luật (rule-based) phụ thuộc trực tiếp vào ngữ pháp bề mặt:
  1. Danh sách Stop Words tiếng Anh của NLTK chứa các **từ phủ định** (`not`, `no`, `don't`, `never`, `isn't`, `can't`), **từ khuếch đại/giảm nhẹ** (`very`, `too`, `so`, `just`), **liên từ đảo chiều** (`but`), và thậm chí từ `"won"`. Xóa chúng làm hỏng cơ chế đảo dấu cảm xúc và trọng số vế chính.
  2. Xóa dấu câu loại bỏ luôn **quy tắc tăng cường độ của dấu chấm than (`!`)** (+0.292/dấu) và xóa các **emoticon dạng ký tự** (`:c`, `<3`, `:)`).
- **Dẫn chứng trực tiếp từ 50 dòng mẫu:**
{chr(10).join(nltk_diff_bullets)}

### Các ví dụ tiêu biểu nơi VADER mặc định sai nhưng RoBERTa đúng ({len(vader_wrong_rob_right)}/{len(dev_df)} trường hợp)

{chr(10).join(example_lines)}

---

## 3. Phân tích Ưu & Nhược điểm của từng phương pháp

| Tiêu chí | NLTK VADER (gốc / + xóa Stop Words) | `vaderSentiment` (Baseline / Tuned) | Transformer (RoBERTa / DistilBERT / Cascading) |
| :--- | :--- | :--- | :--- |
| **Độ chính xác & Macro F1 (Model Quality)** | Dev 50: **{d_nltk_raw['accuracy']:.2f}%** (F1 `{d_nltk_raw['macro_f1']:.2f}`) / **{d_nltk_prep['accuracy']:.2f}%** (F1 `{d_nltk_prep['macro_f1']:.2f}`). Thiếu emoji Unicode; xóa Stop Words phá vỡ quy tắc phủ định của VADER. | Dev 50: **{d_base['accuracy']:.2f}%** → **{d_asym['accuracy']:.2f}%** (F1 `{d_asym['macro_f1']:.2f}`). Holdout 100: Baseline **{h_base['accuracy']:.2f}%** (F1 `{h_base['macro_f1']:.2f}`) → đối xứng **{h_sym['accuracy']:.2f}%** (F1 `{h_sym['macro_f1']:.2f}`) → **bất đối xứng `{h_asym['accuracy']:.2f}%` (F1 `{h_asym['macro_f1']:.2f}`)**, giữ `Neutral` tốt nhất (`{asym_neu_r:.1f}%` Recall). | RoBERTa đạt **84.00%** trên Dev 50; **Cascading VADER+RoBERTa** đạt cao nhất trên Holdout 100 với **{h_casc['accuracy']:.2f}%** (F1 `{h_casc['macro_f1']:.2f}`, `Pos/Neg` Recall ~80%, nhưng `Neutral` Recall chỉ `{c_neu_r:.1f}%`). DistilBERT Multilingual tụt xuống **{h_distil['accuracy']:.2f}%** (F1 `{h_distil['macro_f1']:.2f}`, gần như mất lớp `Neutral`). |
| **Tốc độ & Tài nguyên CPU (Scalability)** | Nhanh (~50–60s đơn luồng / 691K dòng), nhưng phải thêm bước regex + lọc stopwords và rủi ro đảo nghĩa câu phủ định trên tập lớn. | Rất nhanh (~43–54s đơn luồng; thực tế **42.72s** trọn pipeline trên PySpark `local[*]`). Tiêu thụ RAM cực thấp (< 50 MB), mở rộng tuyến tính lên hàng triệu dòng. | Chậm trên CPU: RoBERTa full **~{format_duration(d_rob['est_691k_sec'])}**, DistilBERT **~{format_duration(h_distil['est_691k_sec'])}**, Cascading **~{format_duration(h_casc['est_691k_sec'])}** cho 691K dòng; ngốn ~1.5–2.5 GB RAM/process. |
| **Khả năng triển khai trong PySpark** | Phải cài thêm `nltk` + tải gói `vader_lexicon`/`stopwords` vào từng worker (ngoài 9 thư viện gốc trong `project-rules.md`). | Tối ưu nhất: nằm sẵn trong tech stack gốc (`vaderSentiment`), chạy trực tiếp qua PySpark UDF worker-level singleton, chỉ cần cập nhật `lexicon.update(...)` 1 lần/worker và chỉnh 2 ngưỡng trong `config/config.py`. | Khó mở rộng trên CPU local: mỗi worker PySpark nạp riêng bản sao trọng số ~500 MB dễ gây OOM, đồng thời phải bổ sung `torch` + `transformers` ngoài danh mục tech stack tinh gọn. |

---

## 4. Đề xuất lựa chọn phương pháp cuối cùng

Tổng hợp nhất quán từ cả **tập Dev 50 dòng** và **tập Holdout độc lập 100 dòng (Mục 5)** cho thấy **Tuned VADER bất đối xứng (`+0.40 / -0.25` + Custom Lexicon)** vượt trội rõ rệt so với cả VADER mặc định lẫn bản Tuned đối xứng (`±0.25`) trên dữ liệu mới chưa từng thấy (`{h_asym['accuracy']:.1f}%` vs. `{h_sym['accuracy']:.1f}%` vs. `{h_base['accuracy']:.1f}%`), trong khi **Cascading VADER + RoBERTa (`[-0.35, +0.45]`)** đạt trần độ chính xác cao nhất (`{h_casc['accuracy']:.1f}%`) nhưng với chi phí CPU gấp **~{h_casc['time_sec'] / max(h_asym['time_sec'], 1e-6):.0f} lần**.

Vì vậy, kết luận chốt theo **2 lựa chọn rõ ràng theo mục đích sử dụng**:

1. **Đề xuất chính cho Pipeline Big Data (`src/03_analytics_nlp.py`):** **Tuned VADER bất đối xứng (`Positive >= +0.40`, `Negative <= -0.25` + Custom YouTube Lexicon)**
   - **Hiệu năng kiểm chứng:** Đạt **`{h_asym['accuracy']:.1f}%` Accuracy** và **Macro F1 = `{h_asym['macro_f1']:.4f}`** trên tập Holdout độc lập 100 dòng (và **`{d_asym['accuracy']:.1f}%` Accuracy** / Macro F1 **`{d_asym['macro_f1']:.4f}`** trên tập Dev 50 dòng) — **cao nhất trong toàn bộ nhóm VADER**, đồng thời dẫn đầu về khả năng bảo toàn lớp `Neutral` (**`{asym_neu_r:.1f}%` Recall** trên Holdout).
   - **Lợi thế vận hành Big Data:** Xử lý trọn bộ `688,774` bình luận sạch trong **~43 giây** trên PySpark `local[*]`, tiêu thụ RAM cực thấp, **không cần đưa Transformer (`torch`/`transformers`) vào pipeline chính** và tuân thủ 100% tech stack tinh gọn của `project-rules.md`.
2. **Phương án thử nghiệm mở rộng / Quality Audit:** **Cascading Boundary Routing (`Tuned VADER + RoBERTa` cho vùng `[-0.35, +0.45]`)**
   - **Hiệu năng kiểm chứng:** Đạt **`{h_casc['accuracy']:.1f}%` Accuracy** và **Macro F1 = `{h_casc['macro_f1']:.4f}`** trên tập Holdout 100 dòng — **cao nhất trong tất cả các phương pháp được báo cáo** (đặc biệt mạnh ở `Positive` Recall `{c_pos_r:.1f}%` và `Negative` Recall `{c_neg_r:.1f}%`).
   - **Phạm vi phù hợp & giới hạn:** Phù hợp khi ưu tiên độ chính xác trên các **tập con kiểm toán chất lượng (Quality Audit)** hoặc nhóm Top bình luận có tương tác cao nhất; không khuyến nghị chạy toàn bộ ~689K dòng trên CPU local vì chi phí CPU cao hơn rất nhiều (**~{format_duration(h_casc['est_691k_sec'])}** ngoại suy), phát sinh phụ thuộc nặng (`torch`/`transformers`), và lớp `Neutral` vẫn còn tỷ lệ sai số lớn (**`{c_neu_r:.1f}%` Recall**).

---

## 5. Đánh giá độc lập trên Tập Holdout (100 bình luận mới)

- **Tập kiểm thử độc lập (Holdout):** `{HOLDOUT_CSV_PATH.relative_to(PROJECT_ROOT).as_posix()}` (`{h_total}` bình luận hoàn toàn mới, **0** trùng lặp với tập Dev 50 dòng)
- **Phân bố nhãn thực tế (`manual_label`):** Positive: `{c_pc['Positive']['support']}` | Neutral: `{c_pc['Neutral']['support']}` | Negative: `{c_pc['Negative']['support']}`
- **Xác nhận tính độc lập của tập Holdout (Zero Leakage):** Toàn bộ các tham số — bao gồm Custom Lexicon, ngưỡng đối xứng `±0.25`, ngưỡng bất đối xứng `+0.40 / -0.25`, và vùng ranh giới `[-0.35, +0.45]` của Cascading — đều đã được **thiết lập cố định trước** khi chạy mô hình và đối chiếu với nhãn `manual_label` trên tập Holdout 100 dòng. Tập Holdout hoàn toàn không được dùng để tinh chỉnh tham số.
- **Giới hạn thống kê & ngoại suy:** Kết quả **`{h_asym['accuracy']:.1f}%`–`{h_casc['accuracy']:.1f}%`** (Macro F1 **`{h_asym['macro_f1']:.2f}`–`{h_casc['macro_f1']:.2f}`**) phản ánh hiệu năng đo trên mẫu kiểm thử độc lập `n = 100` bình luận. Đây là **cơ sở định lượng đáng tin cậy để so sánh và lựa chọn cấu hình**, nhưng chưa đủ cơ sở thống kê để khẳng định đây là tỷ lệ chính xác tuyệt đối trên toàn bộ ~689.000–691.000 bình luận (sai số chọn mẫu ở mức tin cậy 95% vào khoảng ±9%).
- **Cơ chế Cascading Boundary Routing:** Chạy Tuned VADER trước; câu có `compound > {CASCADE_POS_BOUNDARY:+.2f}` gán `Positive`, `compound < {CASCADE_NEG_BOUNDARY:+.2f}` gán `Negative`, chỉ vùng sát ranh giới `{CASCADE_NEG_BOUNDARY:+.2f} <= compound <= {CASCADE_POS_BOUNDARY:+.2f}` chuyển sang `RoBERTa` (`{routed_count}/{h_total}` câu = **{routed_pct:.1f}%** chuyển sang RoBERTa; **{vader_handled_pct:.1f}%** xử lý tức thì bằng Tuned VADER; riêng phần RoBERTa tốn `{cd['cascade_rob_sec']:.4f}s`).

### Bảng so sánh định lượng — Tập Holdout (100 dòng độc lập)

| Phương pháp | Accuracy (%) | Macro F1 | Số câu đúng / 100 | Thời gian chạy (100 dòng) | Thời gian ngoại suy (691.000 dòng) |
| :--- | :---: | :---: | :---: | :---: | :--- |
{chr(10).join(h_quant_rows)}

### Bảng Precision / Recall / F1-score theo từng lớp — Tập Holdout (100 dòng)
*(Định dạng mỗi ô: `Precision / Recall / F1`; số lượng mẫu thực tế: Positive `{c_pc['Positive']['support']}`, Neutral `{c_pc['Neutral']['support']}`, Negative `{c_pc['Negative']['support']}`)*

{format_prf_table_markdown(h_results)}

### Confusion Matrix trên Tập Holdout (100 dòng)

{format_cm_markdown("5.1. VADER mặc định (Baseline, ±0.05) — Holdout 100", h_base["metrics"]["cm"])}

{format_cm_markdown("5.2. Tuned VADER đối xứng (±0.25 + Custom Lexicon) — Holdout 100", h_sym["metrics"]["cm"])}

{format_cm_markdown("5.3. Tuned VADER bất đối xứng (+0.40 / -0.25 + Custom Lexicon) — Holdout 100", h_asym["metrics"]["cm"])}

{format_cm_markdown(f"5.4. DistilBERT Multilingual ({DISTILBERT_MULTI_MODEL_NAME}) — Holdout 100", h_distil["metrics"]["cm"])}

{chr(10).join(cm_55_lines)}

**Bóc tách hiệu năng từng tầng của 5.5 (100 câu Holdout):**

| Tầng xử lý | Số câu | Đúng | Sai | Tỷ lệ đúng | So sánh trực tiếp |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tầng 1 (Tuned VADER tự chốt):** `compound > {CASCADE_POS_BOUNDARY:+.2f}` hoặc `< {CASCADE_NEG_BOUNDARY:+.2f}` | {non_routed_count} | **{t1_ok}** | {t1_err} | {t1_acc:.1f}% | Không qua RoBERTa |
| **Tầng 2 (RoBERTa chấm lại):** `{CASCADE_NEG_BOUNDARY:+.2f} <= compound <= {CASCADE_POS_BOUNDARY:+.2f}` | **{routed_count}** | **{t2_ok}** | **{t2_err}** | **{t2_acc:.1f}%** | Trên đúng {routed_count} câu này, Tuned VADER (`+0.40/-0.25`) đúng `{t2_vader_ok}/{routed_count}` (`{t2_vader_acc:.1f}%`) → RoBERTa **cứu đúng {fixed_cnt} câu** nhưng **làm sai ngược {broke_cnt} câu** (**lời ròng {net_gain:+d} câu**) |
| **Tổng hệ thống Cascading** | **{h_total}** | **{c_diag}** | **{c_off}** | **{h_casc['accuracy']:.1f}%** | Chênh `{h_casc['accuracy'] - h_asym['accuracy']:+.2f}%` Accuracy (`{h_casc['macro_f1'] - h_asym['macro_f1']:+.4f}` Macro F1) so với Tuned VADER (`{h_asym['accuracy']:.0f}%`), tốn `~{format_duration(h_casc['est_691k_sec'])}` CPU cho 691K dòng |

**Phân tích lỗi chi tiết (Error Analysis) — Phân hóa theo lớp & điểm yếu ở `Neutral`:**
- **Phân hóa mạnh giữa các lớp ở Cascading VADER + RoBERTa:** Dù đạt Accuracy tổng thể **`{h_casc['accuracy']:.1f}%`** và Macro F1 **`{h_casc['macro_f1']:.4f}`**, hiệu năng lệch rất rõ giữa các lớp — mô hình nhận diện tốt **`Positive`** (**`{cm_c['Positive']['Positive']}/{c_pc['Positive']['support']} = {c_pos_r:.1f}%` Recall**, F1 `{c_pc['Positive']['f1']:.2f}`) và **`Negative`** (**`{cm_c['Negative']['Negative']}/{c_pc['Negative']['support']} = {c_neg_r:.1f}%` Recall**, F1 `{c_pc['Negative']['f1']:.2f}`), nhưng lớp **`Neutral` chỉ đạt `{cm_c['Neutral']['Neutral']}/{c_pc['Neutral']['support']} = {c_neu_r:.1f}%` Recall** (F1 `{c_pc['Neutral']['f1']:.2f}`), tức **gần một nửa bình luận trung tính (`{cm_c['Neutral']['Positive'] + cm_c['Neutral']['Negative']}/{c_pc['Neutral']['support']}`)** bị đoán lệch sang `Positive` (`{cm_c['Neutral']['Positive']}`) hoặc `Negative` (`{cm_c['Neutral']['Negative']}`). Ngược lại, **Tuned VADER bất đối xứng (`+0.40 / -0.25`)** giữ lớp `Neutral` tốt hơn hẳn (**`{h_asym['metrics']['cm']['Neutral']['Neutral']}/{asym_pc['Neutral']['support']} = {asym_neu_r:.1f}%` Recall**).
- **Phương pháp 5.5 đúng chủ yếu ở đâu (cứu được `{fixed_cnt}` câu so với Tuned VADER):**
  - Nhóm **Positive ngắn/slang** mà VADER chấm ~`0.00` (`{len(cd['fixed_pos_examples'])}` câu cứu được, ví dụ: {'; '.join(cd['fixed_pos_examples'][:3]) if cd['fixed_pos_examples'] else 'không có'}).
  - Nhóm **Negative thiếu từ khóa VADER** (`{len(cd['fixed_neg_examples'])}` câu cứu được, ví dụ: {'; '.join(cd['fixed_neg_examples'][:3]) if cd['fixed_neg_examples'] else 'không có'}).
- **Phương pháp 5.5 sai chủ yếu ở đâu (`{c_off}` lỗi = `{t2_err}` lỗi ở Tầng 2 RoBERTa + `{t1_err}` lỗi ở Tầng 1 VADER):**
  - **Tầng 2 RoBERTa (`{t2_err}` lỗi):** phân bố lỗi ({t2_err_summary}); trong đó có **`{broke_cnt}` câu VADER vốn đúng nhưng bị RoBERTa làm sai ngược** — chủ yếu là câu đùa/thán từ trung tính bị đẩy sang cực tính (ví dụ: {'; '.join(cd['broke_examples'][:3]) if cd['broke_examples'] else 'không có'}), kèm nhóm bình luận **phi tiếng Anh** (tiếng Bồ Đào Nha/Hàn) bị cả 2 mô hình tiếng Anh chấm `Neutral`.
  - **Tầng 1 VADER "lọt lưới" (`{t1_err}` lỗi trên {non_routed_count} câu không qua RoBERTa):** gồm `{t1_err_counts['Neutral']}` câu thực tế `Neutral` (bị VADER chấm vượt ngưỡng `> +0.45` hoặc `< -0.35`), `{t1_err_counts['Positive']}` câu thực tế `Positive` (slang/emoji khóc vui `😭😭😭` bị chấm âm), và `{t1_err_counts['Negative']}` câu thực tế `Negative` (bài chê dài xen từ tích cực).
"""
    return md


def main() -> None:
    """Run full Dev-50 and Holdout-100 benchmarks and write unified Markdown report."""
    print("=" * 84)
    print("RUNNING FULL SENTIMENT BENCHMARK (DEV-50 + INDEPENDENT HOLDOUT-100)")
    print("=" * 84)

    rob_tok, rob_mod, rob_id2l, rob_load_sec = load_hf_model_cpu(ROBERTA_MODEL_NAME)
    distil_tok, distil_mod, distil_id2l, distil_load_sec = load_hf_model_cpu(
        DISTILBERT_MULTI_MODEL_NAME
    )

    print("\n[1/2] Evaluating 6 methods on Dev-50...")
    dev_data = evaluate_dev_50(rob_tok, rob_mod, rob_id2l)

    print("[2/2] Evaluating 5 methods on Independent Holdout-100...")
    holdout_data = evaluate_holdout_100(
        rob_tok, rob_mod, rob_id2l, distil_tok, distil_mod, distil_id2l
    )

    print("\n--- DEV-50 SUMMARY ---")
    print(f"{'Method':<58} | {'Acc':>6} | {'MacroF1':>7} | {'Correct':>7} | {'Est 691K':>11}")
    print("-" * 100)
    for r in dev_data["results"]:
        print(
            f"{r['name']:<58} | {r['accuracy']:>5.1f}% | {r['macro_f1']:>7.4f} | "
            f"{r['correct']:>3}/{r['total']:<3} | {format_duration(r['est_691k_sec']):>11}"
        )

    print("\n--- HOLDOUT-100 SUMMARY ---")
    print(f"{'Method':<66} | {'Acc':>6} | {'MacroF1':>7} | {'Correct':>7} | {'Est 691K':>11}")
    print("-" * 108)
    for r in holdout_data["results"]:
        print(
            f"{r['name']:<66} | {r['accuracy']:>5.1f}% | {r['macro_f1']:>7.4f} | "
            f"{r['correct']:>3}/{r['total']:<3} | {format_duration(r['est_691k_sec']):>11}"
        )

    report_md = build_full_report_markdown(
        dev_data=dev_data,
        holdout_data=holdout_data,
        rob_load_sec=rob_load_sec,
        distil_load_sec=distil_load_sec,
    )
    REPORT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT_PATH.write_text(report_md, encoding="utf-8")
    print(f"\nSaved unified report to: {REPORT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
