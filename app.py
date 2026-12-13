"""Streamlit Web App: Executive BI Dashboard & Atomic Data Gate for YouTube Analytics.

Preserves 100% of backend architecture:
  - Reads active published data from MongoDB Atlas (via ``active_release`` pointer)
    with automatic fallback to ``data/aggregated/*.json`` when offline.
  - Validates 3-file atomic uploads via Single Gatekeeper ``validate_input_bundle()``
    in ``data/staging/<run_id>/raw`` before invoking ``run_end_to_end_pipeline()``.
  - Enforces mutual exclusion via ``utils/lock_manager.py`` atomic PID lock.
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.config import (
    AGGREGATED_DIR,
    MANIFEST_PATH,
    MARKETING_QUERY_OUTPUT_PATH,
    MONGO_DB_NAME,
    MONGO_URI,
    PIPELINE_LOCK_PATH,
    STAGING_DIR,
)
from run_pipeline import generate_run_id, load_manifest, run_end_to_end_pipeline
from utils.lock_manager import get_lock_status

step01_mod = importlib.import_module("src.01_data_ingestion")
step05_mod = importlib.import_module("src.05_mongodb_serving")

# ---------------------------------------------------------------------------
# Page Config & Executive Dark SaaS CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="YouTube Analytics & Data Gate",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color Palette (Executive Dark BI)
COLOR_POS = "#00D4AA"     # Teal (Positive / High ER / Healthy)
COLOR_NEG = "#FF4B4B"     # Coral Red (Negative / Dislike Ratio / Priority 1)
COLOR_NEU = "#8B949E"     # Silver Gray (Neutral)
COLOR_WARN = "#F59E0B"    # Amber (Warning / Priority 2)
COLOR_ACCENT = "#58A6FF"  # Sky Blue (Secondary comparison)
PLOT_GRID = "rgba(240, 246, 252, 0.08)"
PLOT_FONT = "#E6EDF3"

st.markdown(
    """
    <style>
    /* Tighten top whitespace */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }

    /* Executive Header Banner */
    .exec-banner {
        background: linear-gradient(135deg, #161B22 0%, #1C2331 100%);
        border: 1px solid #30363D;
        border-radius: 14px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
    }
    .exec-banner-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F0F6FC;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .exec-banner-sub {
        font-size: 0.85rem;
        color: #8B949E;
        margin: 0.2rem 0 0 0;
    }
    .exec-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }
    .badge-pill {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        border: 1px solid #30363D;
        background: #0E1117;
        color: #E6EDF3;
        white-space: nowrap;
    }
    .badge-live {
        border-color: rgba(0, 212, 170, 0.5);
        background: rgba(0, 212, 170, 0.12);
        color: #00D4AA;
    }
    .badge-offline {
        border-color: rgba(245, 158, 11, 0.5);
        background: rgba(245, 158, 11, 0.12);
        color: #F59E0B;
    }

    /* Metric KPI Cards */
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        transition: border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #00D4AA;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        color: #8B949E !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.7rem !important;
        font-weight: 700 !important;
        color: #F0F6FC !important;
    }

    /* Plotly Chart Cards */
    div[data-testid="stPlotlyChart"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 0.5rem 0.6rem 0.2rem 0.6rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
    }

    /* Sidebar Release Card */
    .release-card {
        background: #0E1117;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.82rem;
        line-height: 1.55;
    }
    .release-card-row {
        display: flex;
        justify-content: space-between;
        border-bottom: 1px solid rgba(48, 54, 61, 0.6);
        padding: 0.22rem 0;
    }
    .release-card-row:last-child {
        border-bottom: none;
    }
    .release-k { color: #8B949E; }
    .release-v { color: #E6EDF3; font-family: monospace; font-weight: 600; }

    /* Brand Safety Priority Cards */
    .alert-card {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border: 1px solid #30363D;
        background: #161B22;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
    }
    .alert-p1 {
        border-left: 4px solid #FF4B4B;
        background: linear-gradient(90deg, rgba(255, 75, 75, 0.10) 0%, #161B22 65%);
    }
    .alert-p2 {
        border-left: 4px solid #F59E0B;
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.10) 0%, #161B22 65%);
    }
    .alert-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .alert-num {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F0F6FC;
        line-height: 1.1;
    }
    .alert-desc {
        font-size: 0.8rem;
        color: #8B949E;
        margin-top: 0.3rem;
    }

    /* Subtle Tabs polish */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        padding: 0.6rem 1rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_dark_plotly_style(fig: go.Figure, title: str | None = None, height: int = 430) -> go.Figure:
    """Apply cohesive transparent Executive Dark BI styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif", "color": PLOT_FONT, "size": 12},
        "margin": {"l": 10, "r": 24, "t": 76 if title else 44, "b": 40},
        "hoverlabel": {
            "bgcolor": "#0E1117",
            "bordercolor": "#30363D",
            "font": {"color": "#F0F6FC", "size": 12},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 15, "color": "#F0F6FC"},
            "x": 0.01,
            "xanchor": "left",
            "y": 0.97,
        }
    else:
        layout_kwargs["title"] = None
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor=PLOT_GRID, zerolinecolor=PLOT_GRID, showline=False)
    fig.update_yaxes(gridcolor=PLOT_GRID, zerolinecolor=PLOT_GRID, showline=False)
    return fig


# ---------------------------------------------------------------------------
# Backend Data Loading (100% Unchanged: MongoDB active_release + JSON Fallback)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    """Load active release data from MongoDB Atlas, falling back to local JSONs if offline."""
    manifest = load_manifest(MANIFEST_PATH) or {}
    mkt_local: dict[str, Any] = {}
    if MARKETING_QUERY_OUTPUT_PATH.is_file():
        try:
            mkt_local = json.loads(MARKETING_QUERY_OUTPUT_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mkt_local = {}

    # 1. Try MongoDB Atlas active release first
    try:
        client = step05_mod.get_mongo_client(MONGO_URI, timeout_ms=5_000)
        try:
            db = client[MONGO_DB_NAME]
            rel_meta = step05_mod.get_active_release_metadata(db)

            col_cat = step05_mod.resolve_active_collection_name(db, "category_kpis")
            col_sent = step05_mod.resolve_active_collection_name(db, "sentiment_by_category")
            col_sve = step05_mod.resolve_active_collection_name(db, "sentiment_vs_engagement")
            col_top = step05_mod.resolve_active_collection_name(db, "top_videos_kpis")

            cat_kpis = pd.DataFrame(list(db[col_cat].find({}, {"_id": 0})))
            sent_cat = pd.DataFrame(list(db[col_sent].find({}, {"_id": 0})))
            vid_df = pd.DataFrame(list(db[col_sve].find({}, {"_id": 0})))
            top_vids = pd.DataFrame(list(db[col_top].find({}, {"_id": 0})))

            if not cat_kpis.empty and not vid_df.empty:
                all_p1 = step05_mod.run_pipeline_1_brand_safe_channels(
                    db, return_all_eligible=True, collection_name=col_sve
                )
                p1_sens = step05_mod.compute_pipeline_1_weight_sensitivity(all_p1)
                p1_dr_sens = step05_mod.compute_pipeline_1_threshold_sensitivity(
                    db, collection_name=col_sve
                )
                p2_risks = step05_mod.run_pipeline_2_brand_safety_risks(
                    db, collection_name=col_sve
                )
                return {
                    "source": "MongoDB Live",
                    "release_meta": rel_meta or manifest,
                    "manifest": manifest,
                    "cat_kpis": cat_kpis,
                    "sent_cat": sent_cat,
                    "vid_df": vid_df,
                    "top_vids": top_vids,
                    "p1_channels": pd.DataFrame(all_p1),
                    "p1_sensitivity": p1_sens,
                    "p1_dr_sensitivity": p1_dr_sens,
                    "p2_risks": pd.DataFrame(p2_risks),
                }
        finally:
            client.close()
    except Exception as exc:
        fallback_reason = str(exc)
    else:
        fallback_reason = "MongoDB active collections are empty."

    # 2. Automatic Fallback to local data/aggregated/*.json
    cat_path = AGGREGATED_DIR / "category_kpis.json"
    sent_path = AGGREGATED_DIR / "sentiment_by_category.json"
    sve_path = AGGREGATED_DIR / "sentiment_vs_engagement.json"
    top_path = AGGREGATED_DIR / "top_videos_kpis.json"

    if not (cat_path.is_file() and sve_path.is_file()):
        return {"source": "Unavailable", "error": fallback_reason}

    cat_kpis = pd.read_json(cat_path)
    sent_cat = pd.read_json(sent_path) if sent_path.is_file() else pd.DataFrame()
    vid_df = pd.read_json(sve_path)
    top_vids = pd.read_json(top_path) if top_path.is_file() else pd.DataFrame()

    p1_df = pd.DataFrame(mkt_local.get("pipeline_1_brand_safe_channels", []))
    p2_df = pd.DataFrame(mkt_local.get("pipeline_2_brand_safety_risks", []))

    return {
        "source": "Offline Fallback",
        "fallback_reason": fallback_reason,
        "release_meta": manifest
        or {
            "run_id": mkt_local.get("run_id", "local_snapshot"),
            "published_at": mkt_local.get("published_at", "N/A"),
            "bundle_fingerprint": mkt_local.get("bundle_fingerprint"),
        },
        "manifest": manifest,
        "cat_kpis": cat_kpis,
        "sent_cat": sent_cat,
        "vid_df": vid_df,
        "top_vids": top_vids,
        "p1_channels": p1_df,
        "p1_sensitivity": mkt_local.get("pipeline_1_sensitivity_check", {}),
        "p1_dr_sensitivity": mkt_local.get("pipeline_1_dr_threshold_sensitivity", {}),
        "p2_risks": p2_df,
    }


def _render_validation_report(report: dict[str, Any]) -> None:
    """Render structured validation gate report inside Streamlit."""
    status = report.get("status", "UNKNOWN")
    metrics = report.get("metrics", {})
    if status == "VALID":
        st.success(f"Validation Gate: **VALID** · Overlap `{metrics.get('overlap_rate', 0):.2f}%`")
    elif status in {"INCOMPLETE", "WAITING"}:
        st.warning(f"Validation Gate: **{status}**")
    else:
        st.error(f"Validation Gate: **{status}** — Pipeline bị chặn để bảo vệ dữ liệu active.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Distinct Videos", f"{metrics.get('distinct_video_ids', 0):,}")
    m2.metric("Comment Video IDs", f"{metrics.get('distinct_comment_video_ids', 0):,}")
    m3.metric("Overlap Rate", f"{metrics.get('overlap_rate', 0):.2f}%")

    rows = []
    for fname, fc in report.get("file_checks", {}).items():
        rows.append(
            {
                "File": fname,
                "Exists": "✅" if fc.get("exists") else "❌",
                "Size (MB)": round(fc.get("size_bytes", 0) / (1024 * 1024), 2),
                "Rows": fc.get("row_count", 0),
                "Syntax": "✅" if fc.get("syntax_ok") else "❌",
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    for err in report.get("errors", []):
        st.error(err)
    for warn in report.get("warnings", []):
        st.warning(warn)


def _save_uploaded_file_streaming(uploaded_file: Any, target_path: Path) -> None:
    """Write Streamlit UploadedFile to staging disk in 1 MB chunks."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    uploaded_file.seek(0)
    with target_path.open("wb") as out_fh:
        shutil.copyfileobj(uploaded_file, out_fh, length=1024 * 1024)


# ---------------------------------------------------------------------------
# Load Active Data & Render Compact Executive Sidebar
# ---------------------------------------------------------------------------
data = load_dashboard_data()
release_meta = data.get("release_meta") or {}
lock_state = get_lock_status(PIPELINE_LOCK_PATH)
source_label = data.get("source", "Unavailable")
is_live = source_label == "MongoDB Live"

run_id_str = str(release_meta.get("run_id", "local_snapshot"))
run_id_short = (
    f"{run_id_str[:12]}…{run_id_str[-6:]}"
    if len(run_id_str) > 20
    else run_id_str
)
pub_time_str = str(release_meta.get("published_at", "N/A"))[:19].replace("T", " ")
fp_raw = release_meta.get("bundle_fingerprint") or "N/A"
fp_short = f"{fp_raw[:12]}…" if isinstance(fp_raw, str) and len(fp_raw) > 12 else fp_raw
lock_badge = (
    f"🔒 PID {(lock_state.get('owner') or {}).get('pid')}"
    if lock_state.get("locked")
    else "🟢 Sẵn sàng"
)

with st.sidebar:
    st.markdown("### 📊 Control Center")

    # Compact Release Info Card
    status_dot = "🟢 MongoDB Live" if is_live else ("🟡 Offline Fallback" if source_label == "Offline Fallback" else "🔴 Unavailable")
    st.markdown(
        f"""
        <div class="release-card">
            <div class="release-card-row"><span class="release-k">Nguồn dữ liệu</span><span class="release-v">{status_dot}</span></div>
            <div class="release-card-row"><span class="release-k">Cập nhật (UTC)</span><span class="release-v">{pub_time_str}</span></div>
            <div class="release-card-row"><span class="release-k">SHA-256</span><span class="release-v" title="{fp_raw}">{fp_short}</span></div>
            <div class="release-card-row"><span class="release-k">Atomic Lock</span><span class="release-v">{lock_badge}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Active Run: `{run_id_short}`", help=f"Full Active Run ID: {run_id_str}")

    if st.button("🔄 Làm mới Cache & Dữ liệu", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("<div style='height: 0.4rem'></div>", unsafe_allow_html=True)

    # Collapsed Expander for 3-File Atomic Upload Gate
    with st.expander("📤 Cập nhật Bộ Dữ Liệu Mới (3 Files)", expanded=False):
        st.caption("Chỉ chấp nhận đủ 3 file cùng dataset qua Single Gatekeeper.")
        up_videos = st.file_uploader("1. USvideos.csv", type=["csv"], key="up_videos")
        up_comments = st.file_uploader("2. UScomments.csv", type=["csv"], key="up_comments")
        up_cats = st.file_uploader("3. US_category_id.json", type=["json"], key="up_cats")

        c_opt1, c_opt2 = st.columns(2)
        force_rerun = c_opt1.checkbox("--force", value=False, help="Bỏ qua kiểm tra trùng SHA-256 fingerprint")
        skip_mongo_ui = c_opt2.checkbox("Offline", value=False, help="Không đẩy lên MongoDB Atlas")

        if st.button("🚀 Kiểm tra & Chạy Pipeline", type="primary", width="stretch"):
            if not (up_videos and up_comments and up_cats):
                st.warning("Vui lòng chọn đủ cả 3 file (`USvideos.csv`, `UScomments.csv`, `US_category_id.json`).")
            elif get_lock_status(PIPELINE_LOCK_PATH).get("locked"):
                st.error("Pipeline đang chạy ở tiến trình khác (Atomic Lock đang giữ).")
            else:
                upload_run_id = generate_run_id()
                staging_raw = STAGING_DIR / upload_run_id / "raw"

                with st.status(f"Đang xử lý bundle `{upload_run_id}`...", expanded=True) as status_ui:
                    st.write("📥 Đang lưu 3 file vào khu vực staging cô lập...")
                    _save_uploaded_file_streaming(up_videos, staging_raw / "USvideos.csv")
                    _save_uploaded_file_streaming(up_comments, staging_raw / "UScomments.csv")
                    _save_uploaded_file_streaming(up_cats, staging_raw / "US_category_id.json")

                    st.write("🛡️ Đang chạy Single Gatekeeper Validation (Layer 1 → Layer 3)...")
                    val_report = step01_mod.validate_input_bundle(staging_raw, stability_polls=1)
                    st.session_state["last_validation_report"] = val_report

                    if not val_report["is_valid"]:
                        shutil.rmtree(STAGING_DIR / upload_run_id, ignore_errors=True)
                        status_ui.update(
                            label=f"❌ Validation Gate chặn ({val_report['status']})",
                            state="error",
                            expanded=True,
                        )
                        _render_validation_report(val_report)
                    else:
                        st.write(
                            f"✅ Validation PASS (Overlap `{val_report['metrics']['overlap_rate']:.2f}%`) — "
                            "đang chạy PySpark & Atomic Publish..."
                        )
                        prog_bar = st.progress(0.05)

                        def _ui_progress(stage: str, pct: float, msg: str) -> None:
                            prog_bar.progress(min(1.0, max(0.0, pct)))
                            st.write(f"• **[{stage}]** {msg}")

                        result = run_end_to_end_pipeline(
                            input_dir=staging_raw,
                            force=force_rerun,
                            skip_mongo=skip_mongo_ui,
                            trigger_source="streamlit_upload",
                            run_id=upload_run_id,
                            progress_callback=_ui_progress,
                            stability_polls=1,
                        )

                        if result["status"] == "SUCCESS":
                            status_ui.update(
                                label=f"✅ Publish thành công trong {result['elapsed_sec']}s!",
                                state="complete",
                                expanded=False,
                            )
                            st.cache_data.clear()
                            st.rerun()
                        elif result["status"] == "SKIPPED_DUPLICATE":
                            status_ui.update(
                                label="ℹ️ Trùng SHA-256 fingerprint — bỏ qua chạy lại",
                                state="complete",
                                expanded=True,
                            )
                            st.info("Bật `--force` nếu bạn vẫn muốn chạy lại trên cùng bộ dữ liệu.")
                        else:
                            status_ui.update(
                                label=f"❌ Pipeline dừng ({result['status']}) — đã rollback an toàn",
                                state="error",
                                expanded=True,
                            )
                            st.error(result.get("error", "Unknown error"))

    st.divider()
    st.caption(
        "**Phạm vi phân tích:** Organic YouTube US Trending · PySpark `local[*]` · "
        "Tuned VADER (`+0.40 / -0.25`) · Zero-Downtime MongoDB Atlas."
    )


# ---------------------------------------------------------------------------
# Executive Header Banner
# ---------------------------------------------------------------------------
badge_cls = "badge-live" if is_live else "badge-offline"
badge_txt = "● MongoDB Live" if is_live else "● Offline Fallback"

st.markdown(
    f"""
    <div class="exec-banner">
        <div>
            <p class="exec-banner-title">YouTube Social Media Analytics &amp; Data Gate</p>
            <p class="exec-banner-sub">
                Organic Content Performance · Audience Sentiment (Tuned VADER) · Preliminary Influencer &amp; Risk Screening
            </p>
        </div>
        <div class="exec-badges">
            <span class="badge-pill {badge_cls}">{badge_txt}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if source_label == "Unavailable":
    st.error(f"Không tìm thấy dữ liệu active: {data.get('error')}")
    st.stop()

cat_kpis: pd.DataFrame = data["cat_kpis"]
sent_cat: pd.DataFrame = data["sent_cat"]
vid_df: pd.DataFrame = data["vid_df"]
p1_df: pd.DataFrame = data["p1_channels"]
p2_df: pd.DataFrame = data["p2_risks"]

if "last_validation_report" in st.session_state:
    with st.expander("📋 Kết quả Validation Gate lần upload gần nhất", expanded=False):
        _render_validation_report(st.session_state["last_validation_report"])

# ---------------------------------------------------------------------------
# Executive KPI Cards Row (4 Top-Level Metrics directly under Header)
# ---------------------------------------------------------------------------
total_videos = int(cat_kpis["video_count"].sum())
videos_with_comments = int(len(vid_df))
total_comments = int(sent_cat["analyzed_comments"].sum()) if not sent_cat.empty else int(vid_df["analyzed_comments"].sum())

total_views = int(cat_kpis["total_views"].sum())
weighted_er = (
    (cat_kpis["total_likes"].sum() + cat_kpis["total_comment_count"].sum())
    / max(1, total_views)
    * 100.0
)
weighted_dr = (
    cat_kpis["total_dislikes"].sum()
    / max(1, (cat_kpis["total_likes"].sum() + cat_kpis["total_dislikes"].sum()))
    * 100.0
)
step03_meta = (data.get("manifest") or {}).get("step03_summary") or {}
if (
    step03_meta.get("videos_analyzed") == total_videos
    and step03_meta.get("med_er") is not None
    and step03_meta.get("med_dr") is not None
):
    median_er = float(step03_meta["med_er"])
    median_dr = float(step03_meta["med_dr"])
    median_sample_note = f"n = {total_videos:,} video"
else:
    median_er = float(vid_df["engagement_rate"].median()) if not vid_df.empty else 0.0
    median_dr = float(vid_df["dislike_ratio"].median()) if not vid_df.empty else 0.0
    median_sample_note = f"n = {videos_with_comments:,} video có bình luận"

pos_share = (
    float(sent_cat["positive_count"].sum() / max(1, sent_cat["analyzed_comments"].sum()) * 100.0)
    if not sent_cat.empty and "positive_count" in sent_cat.columns
    else 0.0
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    label="Tổng Video Phân Tích",
    value=f"{total_videos:,}",
    delta=f"{videos_with_comments:,} video có bình luận ({videos_with_comments/max(1,total_videos)*100:.1f}%)",
    delta_color="off",
)
k2.metric(
    label="Bình Luận Đã Chấm Cảm Xúc",
    value=f"{total_comments:,}",
    delta=f"Positive: {pos_share:.1f}% · Tuned VADER",
    delta_color="off",
)
k3.metric(
    label="Trung Vị Engagement Rate",
    value=f"{median_er:.2f}%",
    delta=f"Weighted: {weighted_er:.2f}% ({median_sample_note})",
    delta_color="normal",
)
k4.metric(
    label="Trung Vị Dislike Ratio",
    value=f"{median_dr:.2f}%",
    delta=f"Weighted: {weighted_dr:.2f}% ({median_sample_note})",
    delta_color="inverse",
)

st.markdown("<div style='height: 0.4rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4 Executive Analytics Tabs (Interactive Plotly)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 1. Tổng quan Danh mục",
        "🌟 2. Sàng lọc Influencer (Pipeline 1)",
        "🛡️ 3. Cảnh báo Brand Safety (Pipeline 2)",
        "🔍 4. Khám phá & Tìm kiếm Video",
    ]
)

# ===========================================================================
# TAB 1: Category Overview (Weighted ER vs Median ER + 100% Sentiment Stacked)
# ===========================================================================
with tab1:
    cat_major = cat_kpis[cat_kpis["video_count"] >= 15].copy()
    if "weighted_engagement_rate" not in cat_major.columns:
        cat_major["weighted_engagement_rate"] = cat_major["avg_engagement_rate"]
    cat_major = cat_major.sort_values("weighted_engagement_rate", ascending=True)

    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("**Xếp hạng Weighted ER vs. Median ER theo Danh mục (n ≥ 15)**")
        er_max_val = max(6.8, float(cat_major["weighted_engagement_rate"].max()) * 1.18)
        fig_er = go.Figure()
        fig_er.add_trace(
            go.Bar(
                y=cat_major["category_name"],
                x=cat_major["weighted_engagement_rate"],
                name="Weighted ER (%)",
                orientation="h",
                marker={"color": COLOR_POS, "cornerradius": 4},
                texttemplate="%{x:.2f}%",
                textposition="outside",
                textfont={"size": 10, "color": COLOR_POS},
                cliponaxis=False,
                customdata=cat_major[["video_count", "avg_views", "median_views"]]
                if "median_views" in cat_major.columns
                else None,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Weighted ER: <b>%{x:.2f}%</b><br>"
                    "Videos: %{customdata[0]:,}<br>"
                    "Avg Views: %{customdata[1]:,.0f}<br>"
                    "Median Views: %{customdata[2]:,.0f}<extra></extra>"
                )
                if "median_views" in cat_major.columns
                else "<b>%{y}</b><br>Weighted ER: <b>%{x:.2f}%</b><extra></extra>",
            )
        )
        fig_er.add_trace(
            go.Bar(
                y=cat_major["category_name"],
                x=cat_major["median_engagement_rate"],
                name="Median ER (%)",
                orientation="h",
                marker={"color": COLOR_ACCENT, "cornerradius": 4},
                texttemplate="%{x:.2f}%",
                textposition="outside",
                textfont={"size": 9.5, "color": COLOR_ACCENT},
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Median ER: <b>%{x:.2f}%</b><extra></extra>",
            )
        )
        fig_er.update_layout(
            barmode="group",
            xaxis={"title": "Public Engagement Rate (%)", "range": [0, er_max_val]},
        )
        _apply_dark_plotly_style(fig_er, title=None, height=470)
        st.plotly_chart(fig_er, width="stretch")

    with c_right:
        if not sent_cat.empty:
            st.markdown("**Phân bố Cảm xúc 100% theo Danh mục (Tuned VADER)**")
            sent_major = sent_cat[sent_cat["video_count"] >= 15].sort_values("positive_pct", ascending=True)
            fig_sent = go.Figure()
            for col_name, label, color in [
                ("positive_pct", "Positive (≥ +0.40)", COLOR_POS),
                ("neutral_pct", "Neutral", COLOR_NEU),
                ("negative_pct", "Negative (≤ -0.25)", COLOR_NEG),
            ]:
                fig_sent.add_trace(
                    go.Bar(
                        y=sent_major["category_name"],
                        x=sent_major[col_name],
                        name=label,
                        orientation="h",
                        marker={"color": color},
                        texttemplate="%{x:.1f}%",
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont={"size": 10, "color": "#0E1117" if color != COLOR_NEG else "#FFFFFF"},
                        hovertemplate=f"<b>%{{y}}</b><br>{label}: <b>%{{x:.2f}}%</b><extra></extra>",
                    )
                )
            fig_sent.update_layout(
                barmode="stack",
                xaxis={
                    "title": "Tỷ lệ bình luận (%)",
                    "range": [0, 102],
                    "tickvals": [0, 20, 40, 60, 80, 100],
                },
                uniformtext_minsize=8,
                uniformtext_mode="hide",
            )
            _apply_dark_plotly_style(fig_sent, title=None, height=470)
            st.plotly_chart(fig_sent, width="stretch")

    st.markdown("#### Bảng kiểm chứng độ bền KPI theo Danh mục (Mean vs. Median vs. Weighted)")
    table_cols = [
        c
        for c in [
            "category_name",
            "video_count",
            "weighted_engagement_rate",
            "median_engagement_rate",
            "avg_engagement_rate",
            "avg_views",
            "median_views",
            "p90_views",
            "weighted_dislike_ratio",
        ]
        if c in cat_kpis.columns
    ]
    st.dataframe(
        cat_kpis[table_cols].sort_values("video_count", ascending=False),
        width="stretch",
        hide_index=True,
        column_config={
            "category_name": st.column_config.TextColumn("Danh mục"),
            "video_count": st.column_config.NumberColumn("Số video", format="%d"),
            "weighted_engagement_rate": st.column_config.NumberColumn("Weighted ER (%)", format="%.2f%%"),
            "median_engagement_rate": st.column_config.NumberColumn("Median ER (%)", format="%.2f%%"),
            "avg_engagement_rate": st.column_config.NumberColumn("Avg ER (%)", format="%.2f%%"),
            "avg_views": st.column_config.NumberColumn("Avg Views", format="%,.0f"),
            "median_views": st.column_config.NumberColumn("Median Views", format="%,.0f"),
            "p90_views": st.column_config.NumberColumn("P90 Views", format="%,.0f"),
            "weighted_dislike_ratio": st.column_config.NumberColumn("Weighted DR (%)", format="%.2f%%"),
        },
    )

# ===========================================================================
# TAB 2: Influencer Candidate Screening (Pipeline 1 — Bubble + Z-Score Table)
# ===========================================================================
with tab2:
    st.caption(
        "Thước đo **Relative Equal-Weighted Z-Score** `((z_er + z_pos - z_dr)/3)` xếp hạng tương đối trong nhóm "
        "ứng viên đủ điều kiện — không thay thế báo giá, chuyển đổi hay kiểm toán lịch sử toàn kênh."
    )

    sens = data.get("p1_sensitivity") or {}
    dr_sens = data.get("p1_dr_sensitivity") or {}
    if sens:
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Pool ứng viên đủ điều kiện", f"{sens.get('eligible_channels_pool', len(p1_df))} kênh")
        sm2.metric("Spearman (ER-heavy 50/25/25)", f"{sens.get('spearman_vs_er_heavy_50_25_25', 'N/A')}")
        sm3.metric("Spearman (Pos-heavy 25/50/25)", f"{sens.get('spearman_vs_pos_heavy_25_50_25', 'N/A')}")
        ov7 = (dr_sens.get("dr_lte_7pct") or {}).get("overlap_vs_5pct", "N/A")
        sm4.metric("Top-10 Overlap (DR ≤ 7% vs 5%)", str(ov7))

    if not p1_df.empty:
        f1, f2, f3 = st.columns([1.4, 1, 1])
        cats_avail = ["Tất cả"] + sorted(p1_df["category_name"].dropna().unique().tolist())
        sel_cat = f1.selectbox("Danh mục", cats_avail, key="p1_cat")
        max_vids = int(max(2, p1_df["trending_videos"].max()))
        min_vids = f2.slider("Số video Trending tối thiểu", 2, max_vids, 2)
        max_top_share = f3.slider("Tỷ trọng lượt xem tối đa 1 video (%)", 30, 100, 100)

        filtered_p1 = p1_df[p1_df["trending_videos"] >= min_vids].copy()
        if sel_cat != "Tất cả":
            filtered_p1 = filtered_p1[filtered_p1["category_name"] == sel_cat]
        if "top_video_view_share_pct" in filtered_p1.columns:
            filtered_p1 = filtered_p1[filtered_p1["top_video_view_share_pct"] <= max_top_share]

        if not filtered_p1.empty:
            fig_bub = px.scatter(
                filtered_p1,
                x="avg_positive_pct",
                y="avg_engagement_rate",
                size="trending_videos",
                color="avg_dislike_ratio",
                hover_name="channel_title",
                color_continuous_scale=[[0.0, COLOR_POS], [0.5, COLOR_WARN], [1.0, COLOR_NEG]],
                size_max=42,
                hover_data={
                    "category_name": True,
                    "trending_videos": True,
                    "screening_z_score": ":.3f",
                    "std_engagement_rate": ":.2f",
                    "avg_dislike_ratio": ":.2f",
                    "avg_positive_pct": ":.2f",
                    "avg_engagement_rate": ":.2f",
                },
                labels={
                    "avg_positive_pct": "Avg Positive Sentiment (%)",
                    "avg_engagement_rate": "Avg Public ER (%)",
                    "avg_dislike_ratio": "Avg DR (%)",
                    "trending_videos": "Trending Videos",
                },
            )
            fig_bub.update_traces(marker={"line": {"width": 1.2, "color": "#F0F6FC"}, "opacity": 0.9})
            _apply_dark_plotly_style(
                fig_bub,
                "Bản đồ Ứng viên Influencer (Kích thước = Số video Trending · Màu = Avg Dislike Ratio %)",
                height=430,
            )
            st.plotly_chart(fig_bub, width="stretch")

            st.markdown("#### Bảng xếp hạng Ứng viên theo Relative Z-Score")
            p1_cols = [
                c
                for c in [
                    "channel_title",
                    "category_name",
                    "trending_videos",
                    "screening_z_score",
                    "avg_engagement_rate",
                    "std_engagement_rate",
                    "avg_positive_pct",
                    "avg_dislike_ratio",
                    "top_video_view_share_pct",
                    "total_views",
                ]
                if c in filtered_p1.columns
            ]
            st.dataframe(
                filtered_p1[p1_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "channel_title": st.column_config.TextColumn("Kênh YouTube"),
                    "category_name": st.column_config.TextColumn("Danh mục"),
                    "trending_videos": st.column_config.NumberColumn("Số video", format="%d"),
                    "screening_z_score": st.column_config.NumberColumn("Z-Score", format="%+.3f"),
                    "avg_engagement_rate": st.column_config.NumberColumn("Avg ER", format="%.2f%%"),
                    "std_engagement_rate": st.column_config.NumberColumn("ER Std (±)", format="%.2f"),
                    "avg_positive_pct": st.column_config.ProgressColumn(
                        "Positive %", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "avg_dislike_ratio": st.column_config.NumberColumn("Avg DR", format="%.2f%%"),
                    "top_video_view_share_pct": st.column_config.ProgressColumn(
                        "Top-1 Video Share", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "total_views": st.column_config.NumberColumn("Tổng Views", format="%,d"),
                },
            )
            st.download_button(
                "⬇️ Tải danh sách ứng viên Influencer (CSV)",
                data=filtered_p1[p1_cols].to_csv(index=False).encode("utf-8-sig"),
                file_name="influencer_preliminary_shortlist.csv",
                mime="text/csv",
            )
        else:
            st.info("Không có kênh nào thỏa bộ lọc hiện tại.")
    else:
        st.warning("Chưa có dữ liệu Pipeline 1.")

# ===========================================================================
# TAB 3: Brand Safety Early Warning (Pipeline 2 — Priority Cards + Scatter)
# ===========================================================================
with tab3:
    # Classify all high-reach videos (>=100K views, >=100 comments) into Priority 1 & Priority 2
    high_reach = vid_df[(vid_df["views"] >= 100_000) & (vid_df["analyzed_comments"] >= 100)].copy()
    p1_mask = (high_reach["dislike_ratio"] >= 30.0) | (high_reach["negative_pct"] >= 40.0)
    p2_mask = (~p1_mask) & ((high_reach["dislike_ratio"] >= 15.0) | (high_reach["negative_pct"] >= 30.0))

    n_p1 = int(p1_mask.sum())
    n_p2 = int(p2_mask.sum())

    ac1, ac2, ac3 = st.columns([1, 1, 1.4])
    with ac1:
        st.markdown(
            f"""
            <div class="alert-card alert-p1">
                <div class="alert-title" style="color:#FF4B4B;">● REVIEW_PRIORITY_1 (Cao nhất)</div>
                <div class="alert-num">{n_p1:,} <span style="font-size:0.95rem;font-weight:500;color:#8B949E;">video</span></div>
                <div class="alert-desc">DR ≥ 30% hoặc Negative ≥ 40% (≥100K views, ≥100 cmts)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ac2:
        st.markdown(
            f"""
            <div class="alert-card alert-p2">
                <div class="alert-title" style="color:#F59E0B;">● REVIEW_PRIORITY_2 (Theo dõi)</div>
                <div class="alert-num">{n_p2:,} <span style="font-size:0.95rem;font-weight:500;color:#8B949E;">video</span></div>
                <div class="alert-desc">DR ∈ [15%, 30%) hoặc Negative ∈ [30%, 40%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ac3:
        st.info(
            "**Giới hạn phương pháp luận:** `Dislike Ratio` đo *Audience Dissatisfaction*, `Negative %` là tín hiệu "
            "bổ trợ (`R² = 0.29`, `MAE = 5.95 pp` — không thay thế trực tiếp DR và chưa tách *Target of Sentiment*). "
            "Mọi video gắn cờ đều cần **kiểm duyệt nội dung thủ công** trước khi kết luận Brand Safety."
        )

    st.markdown("<div style='height: 0.4rem'></div>", unsafe_allow_html=True)

    # Scatter plot Dislike Ratio vs Negative %
    plot_bs = high_reach.copy()
    plot_bs["tier"] = "Normal"
    plot_bs.loc[p2_mask, "tier"] = "REVIEW_PRIORITY_2"
    plot_bs.loc[p1_mask, "tier"] = "REVIEW_PRIORITY_1"

    fig_bs = px.scatter(
        plot_bs,
        x="negative_pct",
        y="dislike_ratio",
        color="tier",
        size="views",
        size_max=28,
        hover_name="title",
        color_discrete_map={
            "REVIEW_PRIORITY_1": COLOR_NEG,
            "REVIEW_PRIORITY_2": COLOR_WARN,
            "Normal": COLOR_NEU,
        },
        hover_data={
            "channel_title": True,
            "category_name": True,
            "views": ":,",
            "dislike_ratio": ":.2f",
            "negative_pct": ":.2f",
            "tier": False,
        },
        labels={
            "negative_pct": "Negative Comments (%)",
            "dislike_ratio": "Dislike Ratio (%) — Audience Dissatisfaction",
            "tier": "Mức cảnh báo",
        },
    )
    fig_bs.add_vline(x=30.0, line_dash="dash", line_color=COLOR_WARN, opacity=0.65)
    fig_bs.add_hline(y=15.0, line_dash="dash", line_color=COLOR_WARN, opacity=0.65)
    fig_bs.update_traces(marker={"opacity": 0.78})
    _apply_dark_plotly_style(
        fig_bs,
        "Phân tán Dislike Ratio vs. Negative Comments (%) trên video độ phủ lớn (n ≥ 100K views)",
        height=430,
    )
    st.plotly_chart(fig_bs, width="stretch")

    if not p2_df.empty:
        st.markdown("#### Top 10 Cảnh báo Ưu tiên Rà soát (MongoDB Pipeline 2)")
        st.dataframe(
            p2_df,
            width="stretch",
            hide_index=True,
            column_config={
                "alert_tier": st.column_config.TextColumn("Mức ưu tiên"),
                "category_name": st.column_config.TextColumn("Danh mục"),
                "channel_title": st.column_config.TextColumn("Kênh"),
                "title": st.column_config.TextColumn("Tiêu đề"),
                "views": st.column_config.NumberColumn("Views", format="%,d"),
                "dislike_ratio": st.column_config.ProgressColumn(
                    "Dislike Ratio", min_value=0, max_value=100, format="%.1f%%"
                ),
                "negative_pct": st.column_config.ProgressColumn(
                    "Negative %", min_value=0, max_value=100, format="%.1f%%"
                ),
                "controversy_index": st.column_config.NumberColumn("Backlash Idx", format="%.2f"),
            },
        )

# ===========================================================================
# TAB 4: Video Explorer & Search (Clickable Links + Sentiment Bars)
# ===========================================================================
with tab4:
    st.caption(
        "`Public ER = (Likes + Comments) / Views × 100` gồm cả bình luận tiêu cực/spam; "
        "lưu ý lệch snapshot thu thập Kaggle trên 18.2% video (`analyzed_comments > comment_total`)."
    )

    q1, q2, q3, q4 = st.columns([2.2, 1.1, 1.1, 1.1])
    search_text = q1.text_input("🔎 Tìm kiếm Tiêu đề hoặc Kênh", placeholder="Ví dụ: Apple, VEVO, Dove...")
    cat_opts = ["Tất cả"] + sorted(vid_df["category_name"].dropna().unique().tolist())
    sel_cat_v = q2.selectbox("Danh mục", cat_opts, key="v_cat")
    sel_sent_v = q3.selectbox("Cảm xúc chủ đạo", ["Tất cả", "Positive", "Neutral", "Negative"], key="v_sent")
    sort_by = q4.selectbox(
        "Sắp xếp giảm dần theo",
        ["views", "engagement_rate", "dislike_ratio", "avg_sentiment_score"],
    )

    v_filtered = vid_df.copy()
    if search_text.strip():
        mask = (
            v_filtered["title"].fillna("").str.contains(search_text.strip(), case=False, regex=False)
            | v_filtered["channel_title"].fillna("").str.contains(search_text.strip(), case=False, regex=False)
        )
        v_filtered = v_filtered[mask]
    if sel_cat_v != "Tất cả":
        v_filtered = v_filtered[v_filtered["category_name"] == sel_cat_v]
    if sel_sent_v != "Tất cả":
        v_filtered = v_filtered[v_filtered["dominant_sentiment"] == sel_sent_v]

    v_filtered = v_filtered.sort_values(sort_by, ascending=False).head(250).copy()
    v_filtered["youtube_url"] = "https://www.youtube.com/watch?v=" + v_filtered["video_id"].astype(str)

    st.caption(f"Hiển thị **{len(v_filtered):,}** video đầu tiên khớp điều kiện lọc.")

    v_cols = [
        "title",
        "channel_title",
        "category_name",
        "youtube_url",
        "views",
        "engagement_rate",
        "dislike_ratio",
        "positive_pct",
        "neutral_pct",
        "negative_pct",
        "dominant_sentiment",
    ]
    st.dataframe(
        v_filtered[[c for c in v_cols if c in v_filtered.columns]],
        width="stretch",
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Tiêu đề Video", width="large"),
            "channel_title": st.column_config.TextColumn("Kênh"),
            "category_name": st.column_config.TextColumn("Danh mục"),
            "youtube_url": st.column_config.LinkColumn("Link YouTube", display_text="Mở video ↗"),
            "views": st.column_config.NumberColumn("Views", format="%,d"),
            "engagement_rate": st.column_config.NumberColumn("Public ER", format="%.2f%%"),
            "dislike_ratio": st.column_config.NumberColumn("Dislike Ratio", format="%.2f%%"),
            "positive_pct": st.column_config.ProgressColumn("Positive %", min_value=0, max_value=100, format="%.1f%%"),
            "neutral_pct": st.column_config.ProgressColumn("Neutral %", min_value=0, max_value=100, format="%.1f%%"),
            "negative_pct": st.column_config.ProgressColumn("Negative %", min_value=0, max_value=100, format="%.1f%%"),
            "dominant_sentiment": st.column_config.TextColumn("Chủ đạo"),
        },
    )
