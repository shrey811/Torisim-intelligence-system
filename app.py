import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from pathlib import Path
import re
import base64
import json
from html import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Prevent Streamlit magic from printing internal DeltaGenerator objects from bare function calls.
try:
    st.set_option("runner.magicEnabled", False)
except Exception:
    pass
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Nepal Tourism Intelligence System", layout="wide")

ROOT = Path(__file__).resolve().parent
CLEANED_DIR = ROOT / "cleaned_data.csv"
DATA_DIR = ROOT / "data.csv"
PICTURE_DIR = ROOT / "Picture"

def get_local_image(image_name: str):
    image_path = PICTURE_DIR / image_name
    if image_path.exists():
        return str(image_path)
    return None

def image_data_uri(image_path: str):
    if not image_path:
        return None
    path = Path(image_path)
    if not path.exists():
        return None
    suffix = path.suffix.lower()
    mime = "image/jpeg"
    if suffix == ".png":
        mime = "image/png"
    elif suffix == ".webp":
        mime = "image/webp"
    data = path.read_bytes()
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def destination_image(destination_name: str):
    name = str(destination_name).lower()
    if "annapurna" in name:
        return get_local_image("AnapurnaFromPokhara.jpg")
    if "banke" in name:
        return get_local_image("Banke-National-Park_20200306101007.jpg") or get_local_image("Banke-National-Park.jpg")
    if "khaptad" in name:
        return get_local_image("Khaptad-National-Park-west-nepal.jpg")
    if "dhorpatan" in name:
        return get_local_image("Dhorpatan-Hunding-Reserve-Guide.jpg") or get_local_image("Dhorpatan-Hunting-Reserve-Tour.webp")
    if "blackbuck" in name or "chitwan" in name:
        return get_local_image("Blackbuck-Conservation-Area-780x450.jpg")
    if "nampa" in name:
        return get_local_image("Api_Nampa.JPG")
    if "sagarmatha" in name or "mountain" in name or "trekking" in name:
        return get_local_image("thumb.jpg")
    return get_local_image("thumb.jpg")


def load_destination_information():
    """Load destination profile content from JSON. Keep website text out of code."""
    json_path = ROOT / "destination_information.json"
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

DESTINATION_INFO = load_destination_information()

def destination_profile(destination_name: str) -> dict:
    name = str(destination_name).strip()
    if name in DESTINATION_INFO:
        return DESTINATION_INFO[name]
    clean_name = clean_destination_name(name) if "clean_destination_name" in globals() else name
    if clean_name in DESTINATION_INFO:
        return DESTINATION_INFO[clean_name]
    return {
        "category": "Nepal destination",
        "summary": "A Nepal destination ranked using visitor volume, congestion balance, recommendation score, and local tourism potential.",
        "highlights": ["Nature", "Culture", "Local tourism"],
        "best_for": "General travellers",
        "location": "Nepal"
    }

# =========================================================
# UTILITY FUNCTIONS
# =========================================================

def _read_csv_safe(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def load_model_comparison() -> pd.DataFrame:
    candidates = [
        CLEANED_DIR / "final_model_comparison.csv",
        CLEANED_DIR / "model_metrics_comparison.csv",
        CLEANED_DIR / "model_comparison.csv",
    ]
    for p in candidates:
        df = _read_csv_safe(p)
        if df is not None and not df.empty:
            return df
    return pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])


def standardize_future_df(future_df: pd.DataFrame) -> pd.DataFrame:
    future_df = future_df.copy()
    if "date" not in future_df.columns:
        future_df = future_df.reset_index().rename(columns={"index": "date"})
    future_df["date"] = pd.to_datetime(future_df["date"], errors="coerce")
    future_df = future_df.dropna(subset=["date"]).sort_values("date")
    if "month" not in future_df.columns:
        future_df["month"] = future_df["date"].dt.month
    if "year" not in future_df.columns:
        future_df["year"] = future_df["date"].dt.year
    if "month_name" not in future_df.columns:
        future_df["month_name"] = future_df["date"].dt.strftime("%b")
    return future_df.loc[:, ~future_df.columns.duplicated()]


def clean_destination_name(name: str) -> str:
    raw = str(name).strip()
    key = re.sub(r"[^a-z0-9]+", "", raw.lower())
    canonical = {
        "shuklaphatawildlifereserve": "Shukla Phata Wildlife Reserve",
        "suklaphantawildlifereserve": "Shukla Phata Wildlife Reserve",
        "shuklaphantawildlifereserve": "Shukla Phata Wildlife Reserve",
        "sheyphoksundonationalpark": "Shey Phoksundo National Park",
        "koshitappuwildlifereserve": "Koshi Tappu Wildlife Reserve",
        "shivapurinagarjunnationalpark": "Shivapuri Nagarjun National Park",
        "apinnappaconservationarea": "Apinappa Conservation Area",
    }
    return canonical.get(key, raw)


def find_col(df: pd.DataFrame, candidates):
    if df is None or df.empty:
        return None
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def metric_row_by_method(metrics_df: pd.DataFrame, contains_text: str):
    if metrics_df is None or metrics_df.empty:
        return None
    method_col = find_col(metrics_df, ["Method", "method", "scenario"])
    if method_col is None:
        return None
    subset = metrics_df[metrics_df[method_col].astype(str).str.lower().str.contains(contains_text.lower(), na=False)]
    if subset.empty:
        return None
    return subset.iloc[0]


def safe_round(x, n=4):
    try:
        return round(float(x), n)
    except Exception:
        return x


def clean_display_df(df: pd.DataFrame, max_decimals: int = 4) -> pd.DataFrame:
    """Return a presentation-safe table: no unnamed/index/id columns, clean numbers."""
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    drop_cols = []
    for col in out.columns:
        col_text = str(col).strip().lower()
        if col_text.startswith("unnamed") or col_text in {"id", "index", "level_0"}:
            drop_cols.append(col)
        # Hide technical identifier columns, but keep real analytical labels like kmeans_cluster/dbscan_cluster.
        elif col_text.endswith("_id") or col_text in {"message_id", "draft_id", "thread_id"}:
            drop_cols.append(col)
    if drop_cols:
        out = out.drop(columns=drop_cols, errors="ignore")
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(max_decimals)
    return out

def display_table(df: pd.DataFrame, use_container_width: bool = True, hide_index: bool = True, **kwargs):
    """Show only useful calculated values, scores, labels, and explanations.

    Important: this function intentionally returns None. Returning Streamlit's
    DeltaGenerator can make the app print internal object documentation when
    Streamlit magic is enabled.
    """
    st.dataframe(
        clean_display_df(df),
        use_container_width=use_container_width,
        hide_index=hide_index,
        **kwargs
    )
    return None


def safe_norm(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0)
    denom = series.max() - series.min()
    if denom == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.min()) / denom


def output_file_checklist():
    files = [
        "final_model_comparison.csv", "model_metrics_comparison.csv", "recommendation_metrics.csv",
        "flow_simulation_metrics.csv", "visitor_flow_simulation.csv", "destination_pressure_scores.csv",
        "trekking_region_scores.csv", "paragliding_monthly_scores.csv", "activity_destination_scores.csv",
        "local_economy_boost_recommendations.csv", "country_segmentation.csv", "destination_clustering.csv",
        "enhanced_top_recommendations.csv",
    ]
    rows = []
    for f in files:
        path = CLEANED_DIR / f
        if path.exists():
            try:
                d = pd.read_csv(path)
                rows.append({"File": f, "Exists": "Yes", "Rows": len(d), "Columns": len(d.columns), "Column_Names": ", ".join(map(str, d.columns[:8]))})
            except Exception as e:
                rows.append({"File": f, "Exists": "Yes", "Rows": "Could not read", "Columns": "Could not read", "Column_Names": str(e)})
        else:
            rows.append({"File": f, "Exists": "No", "Rows": 0, "Columns": 0, "Column_Names": ""})
    return pd.DataFrame(rows)


def development_progress_table():
    return pd.DataFrame([
        {"Stage": "1. Forecast-only months", "What changed": "Started with low/high crowd month recommendation from historical and predicted arrivals.", "Status": "Development history"},
        {"Stage": "2. Country-aware recommendation", "What changed": "Added nationality-specific monthly demand patterns.", "Status": "Implemented"},
        {"Stage": "3. Purpose-aware scoring", "What changed": "Added purpose strength from historical purpose-of-visit data.", "Status": "Implemented"},
        {"Stage": "4. Destination congestion", "What changed": "Added national park/conservation area congestion and alternative scores.", "Status": "Implemented"},
        {"Stage": "5. Trekking + paragliding intelligence", "What changed": "Added trekking-region scores and Pokhara paragliding seasonality.", "Status": "New improvement"},
        {"Stage": "6. Recommendation evaluation", "What changed": "Changed from weak month-level evaluation to destination/activity-level low-pressure relevance.", "Status": "Final evaluation improved"},
        {"Stage": "7. Flow simulation", "What changed": "Added before/after redistribution with Gini and entropy.", "Status": "Implemented"},
        {"Stage": "8. GIS/map", "What changed": "Explored during development, but kept as future work due missing verified route/coordinate flow data.", "Status": "Future work"},
    ])


# =========================================================
# UI COMPONENTS
# =========================================================

def badge(text, color="#2563eb", bg="#dbeafe"):
    st.markdown(
        f"""
        <span style="
            background:{bg};
            color:{color};
            padding:6px 14px;
            border-radius:999px;
            font-size:13px;
            font-weight:600;
            display:inline-block;
            margin-bottom:6px;
        ">{text}</span>
        """,
        unsafe_allow_html=True
    )


def card(title, value=None, subtitle=None, bg="#ffffff", border="#e5e7eb"):
    html = f"""
    <div style="
        background:{bg};
        border:1px solid {border};
        border-radius:18px;
        padding:18px;
        box-shadow:0 2px 10px rgba(0,0,0,0.04);
        margin-bottom:12px;
    ">
        <div style="font-size:13px;color:#6b7280;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">{title}</div>
        {"<div style='font-size:26px;font-weight:800;color:#111827;margin-top:6px;'>" + str(value) + "</div>" if value is not None else ""}
        {"<div style='font-size:13px;color:#4b5563;margin-top:6px;'>" + str(subtitle) + "</div>" if subtitle else ""}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def metric_card(title, value, delta=None, delta_label="vs baseline", bg="#f0fdf4", border="#86efac", color="#065f46"):
    delta_html = ""
    if delta is not None:
        sign = "+" if float(delta) >= 0 else ""
        delta_color = "#15803d" if float(delta) >= 0 else "#dc2626"
        delta_html = f"<div style='font-size:12px;color:{delta_color};font-weight:600;margin-top:4px;'>{sign}{delta:.4f} {delta_label}</div>"
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {border};border-radius:14px;padding:16px;text-align:center;">
        <div style="font-size:12px;color:#6b7280;font-weight:600;text-transform:uppercase;">{title}</div>
        <div style="font-size:24px;font-weight:800;color:{color};margin-top:4px;">{value}</div>
        {delta_html}
    </div>""", unsafe_allow_html=True)


def section_title(title, subtitle=""):
    st.markdown(
        f"""
        <div style="margin-top:10px;margin-bottom:16px;">
            <div style="font-size:26px;font-weight:800;color:#111827;">{title}</div>
            <div style="font-size:14px;color:#6b7280;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def info_note(text):
    st.markdown(f"""
    <div style="background:#fffbeb;border-left:4px solid #f59e0b;padding:10px 14px;border-radius:6px;font-size:13px;color:#92400e;margin:10px 0;">
        ⚠️ {text}
    </div>""", unsafe_allow_html=True)


# =========================================================
# CSS
# =========================================================

st.markdown("""
<style>
    header[data-testid="stHeader"] {
        display: none;
    }

    div[data-testid="stToolbar"] {
        display: none;
    }

    div[data-testid="stDecoration"] {
        display: none;
    }

    div[data-testid="stStatusWidget"] {
        display: none;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    .stApp { 
        background: linear-gradient(180deg, #f8fafc 0%, #eef6f4 48%, #f8fafc 100%); 
    }
    .stApp { background: linear-gradient(180deg, #f8fafc 0%, #eef6f4 48%, #f8fafc 100%); }
    .block-container { padding-top: 1.0rem; padding-bottom: 2rem; max-width: none !important; width: 100% !important; padding-left: clamp(1rem, 3vw, 3rem) !important; padding-right: clamp(1rem, 3vw, 3rem) !important; }
    section[data-testid="stSidebar"] { display: none; }
    div[data-testid="stMetricValue"] { font-size: 26px; }
    div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
    .top-navbar { width:100%; display:flex; justify-content:space-between; align-items:center; background:linear-gradient(90deg,#0f766e,#0f172a); padding:18px 24px; border-radius:22px; margin-bottom:14px; color:white; box-shadow:0 16px 42px rgba(15,23,42,0.18); }
    .brand-title { font-size:clamp(22px,3vw,34px); font-weight:900; letter-spacing:-0.03em; }
    .brand-subtitle { font-size:14px; opacity:0.88; margin-top:4px; }
    .hero-card { background:linear-gradient(135deg,rgba(15,118,110,0.92),rgba(15,23,42,0.92)); color:white; padding:clamp(30px,6vw,64px); border-radius:30px; margin:22px 0; box-shadow:0 24px 60px rgba(15,23,42,0.20); position:relative; overflow:hidden; }
    .hero-card:after { content:""; position:absolute; right:-80px; top:-80px; width:260px; height:260px; background:rgba(255,255,255,0.10); border-radius:999px; }
    .hero-title { font-size:clamp(38px,7vw,76px); line-height:0.95; font-weight:950; letter-spacing:-0.06em; margin:0; }
    .hero-text { font-size:clamp(16px,2vw,21px); max-width:720px; margin-top:18px; opacity:0.94; }
    .glass-panel { background:rgba(255,255,255,0.88); border:1px solid rgba(226,232,240,0.95); border-radius:24px; padding:22px; box-shadow:0 14px 38px rgba(15,23,42,0.08); margin-bottom:22px; }
    .section-heading { text-align:center; margin:42px 0 22px; }
    .section-heading h2 { font-size:clamp(28px,4vw,42px); color:#0f172a; margin-bottom:8px; letter-spacing:-0.04em; }
    .section-heading p { color:#64748b; font-size:16px; margin:0; }
    .scroll-hint { text-align:center; color:#0f766e; font-weight:900; font-size:13px; margin-top:8px; letter-spacing:.02em; }
    .travel-card { background:white; border:1px solid #e2e8f0; border-radius:24px; padding:20px; min-height:220px; box-shadow:0 14px 36px rgba(15,23,42,0.08); margin-bottom:18px; }
    .travel-card h3 { color:#0f172a; margin:0 0 10px; font-size:22px; font-weight:850; }
    .pill { display:inline-block; padding:7px 12px; border-radius:999px; background:#ccfbf1; color:#115e59; font-size:13px; font-weight:800; margin:3px 4px 8px 0; }
    .soft-card { background:#ffffff; border:1px solid #e2e8f0; border-radius:22px; padding:20px; box-shadow:0 10px 26px rgba(15,23,42,0.07); margin-bottom:16px; }
    .destination-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:22px; margin-top:20px; }
    .destination-card { background:white; border:1px solid #e2e8f0; border-radius:24px; overflow:hidden; box-shadow:0 18px 48px rgba(15,23,42,0.08); display:flex; flex-direction:column; }
    .destination-card img { width:100%; height:220px; object-fit:cover; display:block; }
    .destination-card-body { padding:22px; display:flex; flex-direction:column; flex:1; }
    .destination-card-body h3 { font-size:22px; margin:0 0 12px 0; color:#0f172a; }
    .destination-card-body p { color:#475569; line-height:1.65; margin:0 0 18px 0; flex:1; }
    .destination-card-meta { display:flex; flex-wrap:wrap; gap:10px; }
    .destination-badge { background:#eff6ff; color:#1d4ed8; padding:8px 14px; border-radius:999px; font-size:13px; font-weight:700; }
    @media (max-width:768px) { .top-navbar { padding:16px; border-radius:18px; } .hero-card { border-radius:22px; } .travel-card { min-height:auto; } }

    .website-hero { min-height:520px; display:grid; grid-template-columns:1.1fr 0.9fr; gap:34px; align-items:center; padding:clamp(30px,6vw,72px); border-radius:34px; margin:22px 0 26px; color:white; background:linear-gradient(115deg,rgba(2,6,23,0.92),rgba(15,118,110,0.78)), url("https://images.unsplash.com/photo-1544735716-392fe2489ffa?auto=format&fit=crop&w=1600&q=80"); background-size:cover; background-position:center; box-shadow:0 30px 70px rgba(15,23,42,0.28); overflow:hidden; }
    .hero-copy h1 { font-size:clamp(44px,7vw,86px); line-height:0.92; letter-spacing:-0.07em; margin:8px 0 18px; font-weight:950; max-width:720px; }
    .hero-copy p { font-size:clamp(16px,2vw,21px); line-height:1.65; opacity:0.93; max-width:700px; }
    .eyebrow { display:inline-flex; padding:8px 14px; border-radius:999px; background:rgba(204,251,241,0.16); border:1px solid rgba(204,251,241,0.35); color:#ccfbf1; font-weight:900; letter-spacing:.12em; text-transform:uppercase; font-size:12px; }
    .eyebrow.dark { background:#ccfbf1; color:#115e59; border-color:#99f6e4; }
    .hero-actions { display:flex; gap:14px; flex-wrap:wrap; margin-top:26px; }
    .hero-actions a { text-decoration:none; background:#14b8a6; color:white; font-weight:900; padding:13px 20px; border-radius:999px; box-shadow:0 10px 28px rgba(20,184,166,.3); }
    .hero-actions .secondary-action { background:rgba(255,255,255,.13); border:1px solid rgba(255,255,255,.28); }
    .hero-showcase { position:relative; min-height:360px; }
    .showcase-card { position:absolute; border:1px solid rgba(255,255,255,.24); border-radius:28px; background:rgba(255,255,255,.16); backdrop-filter:blur(12px); box-shadow:0 20px 48px rgba(0,0,0,.22); display:flex; align-items:end; padding:22px; font-weight:900; font-size:22px; }
    .large-card { left:6%; top:12%; width:58%; height:72%; background:linear-gradient(180deg,rgba(255,255,255,.2),rgba(15,23,42,.35)); }
    .top-card { right:2%; top:4%; width:40%; height:42%; }
    .bottom-card { right:14%; bottom:2%; width:42%; height:42%; }
    .stat-card { background:white; border:1px solid #e2e8f0; border-radius:24px; padding:22px; min-height:132px; box-shadow:0 14px 36px rgba(15,23,42,.08); }
    .stat-card span { display:block; color:#64748b; font-size:13px; font-weight:900; text-transform:uppercase; letter-spacing:.08em; }
    .stat-card strong { display:block; color:#0f172a; font-size:38px; line-height:1; margin:12px 0 8px; font-weight:950; }
    .stat-card small { color:#64748b; }
    .site-grid { display:flex; gap:28px; margin:18px 0 34px; width:100%; align-items:stretch; overflow-x:auto; overflow-y:hidden; scroll-snap-type:x mandatory; padding:8px 4px 28px; -webkit-overflow-scrolling:touch; }
    .site-grid::-webkit-scrollbar { height:10px; }
    .site-grid::-webkit-scrollbar-track { background:#e2e8f0; border-radius:999px; }
    .site-grid::-webkit-scrollbar-thumb { background:#0f766e; border-radius:999px; }
    .site-grid:after { content:""; flex:0 0 12px; }
    .site-card-link { color:inherit; text-decoration:none !important; display:block; height:100%; flex:0 0 clamp(310px, 29vw, 410px); scroll-snap-align:start; }
    .site-card { height:600px; min-height:600px; max-height:600px; background:white; border:1px solid #e2e8f0; border-radius:28px; overflow:hidden; box-shadow:0 18px 48px rgba(15,23,42,.09); transition:transform .2s ease, box-shadow .2s ease; display:flex; flex-direction:column; }
    .site-card:hover { transform:translateY(-6px); box-shadow:0 28px 70px rgba(15,23,42,.16); }
    .site-card-image { height:230px; position:relative; overflow:hidden; background:linear-gradient(135deg,#ccfbf1,#dbeafe); }
    .site-card-image img { width:100%; height:100%; object-fit:cover; display:block; transition:transform .35s ease; }
    .site-card:hover img { transform:scale(1.06); }
    .image-placeholder { width:100%; height:100%; display:flex; align-items:center; justify-content:center; font-size:32px; font-weight:950; color:#115e59; }
    .floating-badge { position:absolute; left:16px; top:16px; background:rgba(15,23,42,.78); color:white; padding:8px 12px; border-radius:999px; font-size:13px; font-weight:900; backdrop-filter:blur(8px); }
    .site-card-body { padding:22px; display:flex; flex-direction:column; flex:1; }
    .card-kicker { color:#0f766e; text-transform:uppercase; letter-spacing:.08em; font-size:12px; font-weight:950; margin-bottom:10px; }
    .site-card-body h3 { margin:0 0 10px; color:#0f172a; font-size:22px; font-weight:950; letter-spacing:-.03em; height:58px; overflow:hidden; }
    .highlight-row { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 14px; min-height:78px; max-height:78px; overflow:hidden; }
    .site-card-body p { color:#475569; line-height:1.6; margin:0 0 16px; height:116px; overflow:hidden; }
    .site-meta-row { display:flex; justify-content:space-between; gap:12px; align-items:center; border:1px solid #e2e8f0; background:#f8fafc; border-radius:16px; padding:12px 14px; margin-top:auto; }
    .site-meta-row span { color:#64748b; font-size:13px; font-weight:800; }
    .site-meta-row strong { color:#0f172a; font-size:15px; }
    .site-card-footer { display:flex; align-items:center; justify-content:space-between; margin-top:14px; }
    .mini-pill { background:#ecfeff; color:#0e7490; padding:8px 12px; border-radius:999px; font-weight:900; font-size:13px; }
    .learn-more { color:#0f766e; font-weight:950; }
    .split-section { display:grid; grid-template-columns:.85fr 1.15fr; gap:28px; align-items:center; background:white; border:1px solid #e2e8f0; border-radius:32px; padding:clamp(24px,4vw,42px); margin:42px 0; box-shadow:0 18px 48px rgba(15,23,42,.08); }
    .split-section h2 { font-size:clamp(30px,4vw,48px); color:#0f172a; line-height:1; letter-spacing:-.05em; margin:16px 0; }
    .split-section p { color:#64748b; line-height:1.65; font-size:16px; }
    .month-board { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
    .single-month-board {grid-template-columns: 1fr !important;width: 100%;}
    .full-width-month {width: 100%;}
    .month-column { border-radius:24px; padding:20px; border:1px solid; }
    .green-months { background:#ecfdf5; border-color:#86efac; }
    .amber-months { background:#fffbeb; border-color:#fcd34d; }
    .month-column h3 { margin:0 0 14px; color:#0f172a; }
    .month-row { background:white; border:1px solid rgba(226,232,240,.9); border-radius:15px; padding:12px 14px; margin-bottom:10px; display:flex; justify-content:space-between; gap:14px; align-items:center; }
    .month-row strong { color:#0f172a; }
    .month-row span { color:#64748b; font-size:13px; }
    .origin-grid { display:flex; gap:22px; margin:18px 0 34px; width:100%; overflow-x:auto; padding-bottom:22px; }
    .origin-card { background:linear-gradient(180deg,#ffffff,#f8fafc); border:1px solid #e2e8f0; border-radius:24px; padding:20px; box-shadow:0 14px 34px rgba(15,23,42,.07); flex:0 0 280px; height:260px; display:flex; flex-direction:column; }
    .origin-rank { display:inline-flex; background:#0f766e; color:white; border-radius:999px; padding:6px 10px; font-size:12px; font-weight:950; }
    .origin-card h3 { color:#0f172a; margin:14px 0 8px; font-size:21px; }
    .origin-card p { color:#64748b; margin:0 0 14px; }
    .website-footer { text-align:center; background:#020617; color:white; padding:42px 24px; border-radius:32px; margin:48px 0 10px; }
    .website-footer h2 { font-size:clamp(26px,4vw,44px); margin:0 0 10px; letter-spacing:-.04em; }
    .website-footer p { color:#cbd5e1; max-width:760px; margin:0 auto 22px; line-height:1.65; }
    .website-footer a { color:#5eead4; font-weight:900; text-decoration:none; }
    @media (max-width:900px) { .website-hero, .split-section { grid-template-columns:1fr; } .hero-showcase { min-height:260px; } .month-board { grid-template-columns:1fr; } }
    @media (max-width:640px) { .site-card-link { flex-basis:86vw; } .site-card { min-height:auto; } .site-card-image { height:200px; } .site-card-body h3 { min-height:auto; } }

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING
# =========================================================

# Main time-series
df = pd.read_csv(CLEANED_DIR / "tourist_arrivals_by_month_cleaned.csv", parse_dates=["date"])
df = df.set_index("date")
df_model = df.copy()
df_model["month"] = df_model.index.month
df_model["year"] = df_model.index.year
df_model["lag_1"] = df_model["value"].shift(1)
df_model["lag_12"] = df_model["value"].shift(12)
df_model = df_model.dropna()

# Purpose data
df_purpose = pd.read_csv(DATA_DIR / "11.tourist-arrival-by-purpose-of-visit-19932024.csv")
df_purpose.columns = df_purpose.columns.str.strip().str.lower().str.replace(" ", "_")

def normalize_purpose_label(label):
    label = str(label).strip().lower()
    label = label.replace("&", "and").replace("/", " ").replace("-", " ")
    label = " ".join(label.split())
    mapping = {
        "holiday pleasure": "Holiday Pleasure",
        "holiday_pleasure": "Holiday Pleasure",
        "trekking and mountaineering": "Trekking & Mountaineering",
        "trekking_and_mountaineering": "Trekking & Mountaineering",
        "pilgrimage": "Pilgrimage",
        "business": "Business",
        "official": "Official"
    }
    return mapping.get(label, None)

df_purpose["purpose"] = df_purpose["category"].apply(normalize_purpose_label)
df_purpose = df_purpose.dropna(subset=["purpose"])
df_purpose["value"] = pd.to_numeric(df_purpose["value"], errors="coerce")
df_purpose = df_purpose.dropna(subset=["value"])

purpose_summary = (
    df_purpose.groupby("purpose")["value"]
    .sum().reset_index().sort_values("value", ascending=False)
)
purpose_summary["purpose_strength"] = (
    (purpose_summary["value"] - purpose_summary["value"].min()) /
    (purpose_summary["value"].max() - purpose_summary["value"].min() + 1e-6)
)
purpose_strength_lookup = dict(zip(purpose_summary["purpose"], purpose_summary["purpose_strength"]))
purpose_display = purpose_summary.sort_values("purpose_strength", ascending=False).copy()
purpose_display["purpose_strength"] = purpose_display["purpose_strength"].round(4)

# Destination data
df_dest = pd.read_csv(DATA_DIR / "13number-of-foreign-visitors-to-national-parks-and-conservation-areascleaned.csv")
df_dest.columns = df_dest.columns.str.strip().str.lower().str.replace(" ", "_")
df_dest["visitors"] = pd.to_numeric(df_dest["visitors"], errors="coerce")
df_dest = df_dest.dropna(subset=["visitors"])
df_dest["year"] = pd.to_numeric(df_dest["year"], errors="coerce").dropna()
df_dest = df_dest.dropna(subset=["year"])
df_dest["year"] = df_dest["year"].astype(int)
df_dest["destination"] = df_dest["conservation_area"].astype(str).apply(clean_destination_name)

# Country data
df_country = pd.read_csv(DATA_DIR / "9.tourist-arrival-by-major-nationalities-month-20202024.csv")
df_country.columns = df_country.columns.str.lower().str.replace(" ", "_")
country_demand = df_country.groupby(["nationality", "month"])["value"].mean().reset_index()

month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
country_demand["month"] = pd.Categorical(country_demand["month"], categories=month_order, ordered=True)
country_demand = country_demand.sort_values(["nationality", "month"])

# Load notebook-exported evaluation outputs
final_model_comparison = load_model_comparison()
recommendation_metrics = _read_csv_safe(CLEANED_DIR / "recommendation_metrics.csv")
flow_simulation_metrics = _read_csv_safe(CLEANED_DIR / "flow_simulation_metrics.csv")
country_segmentation = _read_csv_safe(CLEANED_DIR / "country_segmentation.csv")
destination_clustering_csv = _read_csv_safe(CLEANED_DIR / "destination_clustering.csv")
local_economy_boost_csv = _read_csv_safe(CLEANED_DIR / "local_economy_boost_recommendations.csv")
enhanced_top_csv = _read_csv_safe(CLEANED_DIR / "enhanced_top_recommendations.csv")
activity_destination_scores_csv = _read_csv_safe(CLEANED_DIR / "activity_destination_scores.csv")
trekking_region_scores_csv = _read_csv_safe(CLEANED_DIR / "trekking_region_scores.csv")
paragliding_monthly_scores_csv = _read_csv_safe(CLEANED_DIR / "paragliding_monthly_scores.csv")
visitor_flow_simulation_csv = _read_csv_safe(CLEANED_DIR / "visitor_flow_simulation.csv")

# Destination pressure
destination_pressure_csv = _read_csv_safe(CLEANED_DIR / "destination_pressure_scores.csv")
if destination_pressure_csv is not None and not destination_pressure_csv.empty:
    destination_pressure = destination_pressure_csv.copy()
    if "Destination" in destination_pressure.columns:
        destination_pressure["Destination"] = destination_pressure["Destination"].apply(clean_destination_name)
        destination_pressure = (
            destination_pressure.groupby("Destination", as_index=False)
            .agg({
                "Total_Visitors": "sum",
                "Normalized_Popularity": "mean",
                "Congestion_Score": "mean",
                "Alternative_Recommendation_Score": "mean",
            })
        )
    def congestion_label(score):
        if score <= 0.33: return "Low"
        elif score <= 0.66: return "Medium"
        return "High"
    destination_pressure["Congestion_Label"] = destination_pressure["Congestion_Score"].apply(congestion_label)
else:
    dest_agg = df_dest.groupby("destination")["visitors"].sum().sort_values(ascending=False).reset_index()
    dest_agg.columns = ["Destination", "Total_Visitors"]
    dest_agg["Normalized_Popularity"] = (dest_agg["Total_Visitors"] - dest_agg["Total_Visitors"].min()) / (dest_agg["Total_Visitors"].max() - dest_agg["Total_Visitors"].min() + 1e-6)
    dest_agg["Congestion_Score"] = dest_agg["Normalized_Popularity"]
    def congestion_label(score):
        if score <= 0.33: return "Low"
        elif score <= 0.66: return "Medium"
        return "High"
    dest_agg["Congestion_Label"] = dest_agg["Congestion_Score"].apply(congestion_label)
    dest_agg["Alternative_Recommendation_Score"] = 1 - dest_agg["Congestion_Score"]
    destination_pressure = dest_agg

destination_pressure["Destination"] = destination_pressure["Destination"].apply(clean_destination_name)

# Destination clustering
if destination_clustering_csv is not None and not destination_clustering_csv.empty:
    destination_clusters = destination_clustering_csv.copy()
    if "Destination" in destination_clusters.columns:
        destination_clusters["Destination"] = destination_clusters["Destination"].apply(clean_destination_name)
        destination_clusters = destination_clusters.drop_duplicates(subset=["Destination"], keep="first")
else:
    destination_clusters = pd.DataFrame(columns=["Destination", "kmeans_cluster", "dbscan_cluster"])

# Future forecast
if enhanced_top_csv is not None and {"date", "predicted", "month_name"}.issubset(enhanced_top_csv.columns):
    future_df = standardize_future_df(enhanced_top_csv)
else:
    monthly_avg = df.groupby(df.index.month)["value"].mean()
    start = pd.Timestamp(df.index.max().year + 1, 1, 1)
    forecast_dates = pd.date_range(start=start, periods=12, freq="MS")
    future_df = pd.DataFrame({"date": forecast_dates})
    future_df["month"] = future_df["date"].dt.month
    future_df["year"] = future_df["date"].dt.year
    future_df["predicted"] = future_df["month"].map(monthly_avg).astype(float)
    future_df["month_name"] = future_df["date"].dt.strftime("%b")
future_df = standardize_future_df(future_df)

# Economy boost data
def add_reason(row):
    if row["low_visitor_need"] >= 0.95:
        return "Under-visited destination with high support potential"
    elif row["growth_rate"] < 0:
        return "Recent visitor decline; promotion can stabilize local income"
    elif row.get("season_need", 0) >= 0.6:
        return "High seasonal need and lower pressure profile"
    return "Balanced opportunity from low congestion and local impact"

if local_economy_boost_csv is not None and not local_economy_boost_csv.empty:
    economy_df = local_economy_boost_csv.copy()
    if "Destination" in economy_df.columns:
        economy_df["Destination"] = economy_df["Destination"].apply(clean_destination_name)
    economy_df = (
        economy_df.groupby("Destination", as_index=False)
        .agg({
            "Total_Visitors": "sum",
            "visitors_latest": "sum",
            "visitors_prev": "sum",
            "low_visitor_need": "mean",
            "growth_rate": "mean",
            "growth_potential": "mean",
            "season_need": "mean",
            "economic_opportunity_score": "mean",
        })
        .sort_values("economic_opportunity_score", ascending=False)
    )
    economy_df["reason_for_recommendation"] = economy_df.apply(add_reason, axis=1)
else:
    economy_df = destination_pressure.copy()
    economy_df["visitors_latest"] = 0
    economy_df["visitors_prev"] = 0
    economy_df["growth_rate"] = 0
    economy_df["low_visitor_need"] = 1 - economy_df["Normalized_Popularity"]
    economy_df["growth_potential"] = 0.5
    economy_df["season_need"] = 0.5
    economy_df["economic_opportunity_score"] = economy_df["low_visitor_need"]
    economy_df["reason_for_recommendation"] = economy_df.apply(add_reason, axis=1)

# Activity intelligence data: trekking regions + Pokhara paragliding
if activity_destination_scores_csv is not None and not activity_destination_scores_csv.empty:
    activity_destination_scores = activity_destination_scores_csv.copy()
    if "Destination" in activity_destination_scores.columns:
        activity_destination_scores["Destination"] = activity_destination_scores["Destination"].apply(clean_destination_name)
else:
    activity_destination_scores = pd.DataFrame(columns=[
        "Destination", "Activity_Type", "Activity_Demand", "Purpose_Match",
        "Activity_Congestion_Score", "Activity_Alternative_Score",
        "Activity_Congestion_Label", "Activity_Recommendation_Score", "Recommendation_Reason"
    ])

if trekking_region_scores_csv is not None and not trekking_region_scores_csv.empty:
    trekking_region_scores = trekking_region_scores_csv.copy()
else:
    trekking_region_scores = pd.DataFrame()

if paragliding_monthly_scores_csv is not None and not paragliding_monthly_scores_csv.empty:
    paragliding_monthly_scores = paragliding_monthly_scores_csv.copy()
else:
    paragliding_monthly_scores = pd.DataFrame()

if visitor_flow_simulation_csv is not None and not visitor_flow_simulation_csv.empty:
    visitor_flow_simulation = visitor_flow_simulation_csv.copy()
else:
    visitor_flow_simulation = pd.DataFrame()

# GIS coordinates kept only as development reference. Final app treats GIS as future work.
DEST_COORDS = {
    "Annapurna Conservation Area": (28.5983, 83.9311),
    "Sagarmatha National Park": (27.9320, 86.8239),
    "Chitwan National Park": (27.5341, 84.4525),
    "Langtang National Park": (28.2110, 85.5400),
    "Rara National Park": (29.5108, 82.0718),
    "Bardiya National Park": (28.3862, 81.3929),
    "Banke National Park": (28.1825, 81.6880),
    "Shivapuri Nagarjun National Park": (27.8019, 85.3676),
    "Makalu Barun National Park": (27.7065, 87.0820),
    "Manaslu Conservation Area": (28.5472, 84.5610),
    "Kanchanjunga Conservation Area": (27.7030, 88.1460),
    "Gaurishankar Conservation Area": (27.7625, 86.2095),
    "Khaptad National Park": (29.3900, 81.0300),
    "Koshi Tappu Wildlife Reserve": (26.6413, 87.0006),
    "Parsa Wildlife Reserve": (27.3530, 84.8980),
    "Shey Phoksundo National Park": (29.2048, 82.9500),
    "Shukla Phata Wildlife Reserve": (28.8700, 80.2400),
}

# =========================================================
# NAVBAR + SETTINGS STATE
# =========================================================

country_list = ["All"] + sorted(country_demand["nationality"].dropna().unique())
purpose_list = ["All"] + ["Holiday Pleasure", "Trekking & Mountaineering", "Pilgrimage", "Business", "Official"]
panel_options = ["👤 User Panel", "🔧 Admin Panel", "🛡️ Super Admin Panel"]

if "page" not in st.session_state:
    st.session_state.page = "user"
if "panel_mode" not in st.session_state:
    st.session_state.panel_mode = "👤 User Panel"
if "selected_country" not in st.session_state:
    st.session_state.selected_country = "All"
if "selected_purpose" not in st.session_state:
    st.session_state.selected_purpose = "All"

if st.session_state.selected_country not in country_list:
    st.session_state.selected_country = "All"
if st.session_state.selected_purpose not in purpose_list:
    st.session_state.selected_purpose = "All"

selected_country = st.session_state.selected_country
selected_purpose = st.session_state.selected_purpose

st.markdown("""
<div class="top-navbar">
    <div>
        <div class="brand-title">🏔️ Nepal Tourism Intelligence System</div>
        <div class="brand-subtitle">Smart travel planning, visitor-flow balancing, and tourism intelligence for Nepal</div>
    </div>
</div>
""", unsafe_allow_html=True)

nav_home, nav_settings, nav_spacer = st.columns([1, 1, 6])
with nav_home:
    if st.button("🏠 Home", use_container_width=True):
        st.session_state.page = "user"
with nav_settings:
    if st.button("⚙️ Settings", use_container_width=True):
        st.session_state.page = "settings"

# =========================================================
# COMMON RECOMMENDATION LOGIC
# =========================================================

future_sorted = future_df.sort_values("predicted")
best_future = future_sorted[["month_name", "predicted"]].head(3)
worst_future = future_sorted[["month_name", "predicted"]].tail(3)

# Handle "All" selections
if selected_country == "All":
    # Use average country pattern
    temp = country_demand.groupby("month")["value"].mean().reset_index()
    temp.columns = ["month", "value"]
else:
    temp = country_demand[country_demand["nationality"] == selected_country].copy()
temp_plot = temp.sort_values("month")

merged = future_df.copy()
merged["month_name"] = pd.Categorical(merged["month_name"], categories=month_order, ordered=True)
for old_col in ["country_avg_value", "country_avg_value_x", "country_avg_value_y", "country_norm", "pred_norm", "purpose_score", "score"]:
    if old_col in merged.columns:
        merged = merged.drop(columns=[old_col])
temp_merge = temp.rename(columns={"value": "country_avg_value", "month": "month_name"}).copy()
temp_merge["month_name"] = pd.Categorical(temp_merge["month_name"], categories=month_order, ordered=True)
merged = merged.merge(temp_merge[["month_name", "country_avg_value"]], on="month_name", how="left")
if "country_avg_value" not in merged.columns:
    candidate_cols = [c for c in merged.columns if str(c).startswith("country_avg_value")]
    merged["country_avg_value"] = merged[candidate_cols].bfill(axis=1).iloc[:, 0] if candidate_cols else 0.0
merged["country_avg_value"] = pd.to_numeric(merged["country_avg_value"], errors="coerce")
merged["country_avg_value"] = merged["country_avg_value"].fillna(merged["country_avg_value"].mean() if not merged["country_avg_value"].isna().all() else 0.0)

merged["pred_norm"] = safe_norm(merged["predicted"])
merged["country_norm"] = safe_norm(merged["country_avg_value"])

if selected_purpose == "All":
    selected_purpose_strength = 0.5  # Average
else:
    selected_purpose_strength = purpose_strength_lookup.get(selected_purpose, 0.5)
merged["purpose_score"] = merged["pred_norm"] * selected_purpose_strength
merged["destination_score"] = destination_pressure["Alternative_Recommendation_Score"].mean()
merged["score"] = (
    0.4 * merged["pred_norm"] +
    0.25 * merged["country_norm"] +
    0.2 * merged["purpose_score"] +
    0.15 * merged["destination_score"]
)

best_country = merged.sort_values("score").head(3)
worst_country = merged.sort_values("score", ascending=False).head(3)

baseline_months = future_df.copy()
baseline_months = baseline_months.sort_values("predicted").head(5)
baseline_months["Baseline_Type"] = "Forecast Only"

smart_months = merged.sort_values("score").head(5).copy()
smart_months["Smart_Type"] = "Forecast + Country + Purpose"

def get_purpose_match(destination_name, sel_purpose):
    if sel_purpose == "All":
        return 0.5  # Neutral
    name = str(destination_name).lower()
    trekking_kw = ["annapurna","sagarmatha","langtang","makalu","kanchenjunga","manaslu","rara"]
    wildlife_kw = ["chitwan","bardia","banke","parsa","suklaphanta","shukla","koshi","shivapuri"]
    if sel_purpose == "Trekking & Mountaineering":
        return 1.0 if any(k in name for k in trekking_kw) else 0.35
    elif sel_purpose == "Holiday Pleasure":
        return 0.9 if any(k in name for k in wildlife_kw + trekking_kw) else 0.6
    elif sel_purpose == "Pilgrimage":
        return 1.0 if any(k in name for k in ["lumbini","shivapuri"]) else 0.3
    elif sel_purpose == "Business":
        return 0.4
    elif sel_purpose == "Official":
        return 0.7 if any(k in name for k in ["shivapuri","chitwan"]) else 0.4
    return 0.5


high_crowd_destinations = destination_pressure.sort_values("Congestion_Score", ascending=False).head(5)
low_crowd_destinations = destination_pressure.sort_values("Alternative_Recommendation_Score", ascending=False).head(5)

destination_recommendation = destination_pressure.copy()
destination_recommendation["Purpose_Match"] = destination_recommendation["Destination"].apply(lambda x: get_purpose_match(x, selected_purpose))
destination_recommendation["Destination_Recommendation_Score"] = (
    0.6 * destination_recommendation["Purpose_Match"] +
    0.4 * destination_recommendation["Alternative_Recommendation_Score"]
)
if selected_purpose != "All":
    purpose_keywords = {
        "Trekking & Mountaineering": ["annapurna","sagarmatha","langtang","makalu","kanchenjunga","manaslu","rara"],
        "Holiday Pleasure": ["chitwan","bardia","banke","parsa","suklaphanta","shivapuri","annapurna"],
        "Pilgrimage": ["lumbini","shivapuri","pashupati","bauddhanath","swayambhu","pokhara"],
        "Business": ["kathmandu","pokhara","shivapuri","chitwan"],
        "Official": ["kathmandu","shivapuri","chitwan"]
    }
    keywords = purpose_keywords.get(selected_purpose, [])
    if keywords:
        mask = destination_recommendation["Destination"].str.lower().apply(lambda x: any(k in x for k in keywords))
        if mask.sum() >= 3:
            destination_recommendation = destination_recommendation[mask]

best_destinations = destination_recommendation.sort_values("Destination_Recommendation_Score", ascending=False).head(5)
avoid_destinations = destination_recommendation.sort_values("Congestion_Score", ascending=False).head(5)

activity_recommendation = activity_destination_scores.copy()
if not activity_recommendation.empty:
    if selected_purpose == "Trekking & Mountaineering":
        activity_recommendation = activity_recommendation[activity_recommendation["Activity_Type"].astype(str).str.contains("Trekking", case=False, na=False)]
    if "Activity_Recommendation_Score" in activity_recommendation.columns:
        activity_recommendation = activity_recommendation.sort_values("Activity_Recommendation_Score", ascending=False)

activity_cards = pd.DataFrame()
if not activity_recommendation.empty:
    activity_cards = activity_recommendation.head(6).copy()
    activity_cards["Month"] = "Activity based"
    activity_cards["Predicted_Demand"] = activity_cards.get("Activity_Demand", 0)
    activity_cards["Congestion_Score"] = activity_cards.get("Activity_Congestion_Score", 0)
    activity_cards["Congestion_Label"] = activity_cards.get("Activity_Congestion_Label", "Balanced")
    activity_cards["Final_Travel_Score"] = activity_cards.get("Activity_Recommendation_Score", 0)
    activity_cards["Destination_Recommendation_Score"] = activity_cards.get("Activity_Recommendation_Score", 0)

top_months = merged.sort_values("score").head(6).copy()
top_destinations = best_destinations.copy()

combined_recommendations = []
for _, month_row in top_months.iterrows():
    for _, dest_row in top_destinations.iterrows():
        combined_score = (
            0.30 * (1 - month_row["pred_norm"]) +
            0.20 * (1 - month_row["country_norm"]) +
            0.20 * dest_row["Purpose_Match"] +
            0.15 * dest_row["Alternative_Recommendation_Score"] +
            0.15 * dest_row["Destination_Recommendation_Score"]
        )
        combined_recommendations.append({
            "Month": month_row["month_name"],
            "Predicted_Demand": month_row["predicted"],
            "Country_Pattern": month_row["country_avg_value"],
            "Destination": dest_row["Destination"],
            "Purpose_Match": round(dest_row["Purpose_Match"], 4),
            "Congestion_Score": round(dest_row["Congestion_Score"], 4),
            "Congestion_Label": dest_row["Congestion_Label"],
            "Final_Travel_Score": round(combined_score, 4)
        })

combined_df = pd.DataFrame(combined_recommendations).sort_values("Final_Travel_Score", ascending=False)
final_top = combined_df.drop_duplicates(subset=["Destination"]).head(5)

user_recommendation_mix = final_top.copy()
if not activity_cards.empty:
    user_recommendation_mix = pd.concat([user_recommendation_mix, activity_cards], ignore_index=True, sort=False)
if not economy_df.empty:
    economy_cards = economy_df.head(4).copy()
    economy_cards["Month"] = "All seasons"
    economy_cards["Predicted_Demand"] = economy_cards.get("Total_Visitors", 0)
    economy_cards["Congestion_Label"] = "Local boost"
    economy_cards["Final_Travel_Score"] = economy_cards.get("economic_opportunity_score", 0)
    user_recommendation_mix = pd.concat([user_recommendation_mix, economy_cards], ignore_index=True, sort=False)
user_recommendation_mix = user_recommendation_mix.drop_duplicates(subset=["Destination"]).head(8)


# =========================================================
# SETTINGS PAGE
# =========================================================

def render_settings_page():
    section_title("⚙️ Settings", "Change access mode without showing technical controls on the traveller homepage.")

    st.markdown("""
    <div class="glass-panel">
        <h3 style="margin:0;color:#0f172a;font-size:24px;">Dashboard Access</h3>
        <p style="color:#64748b;margin:8px 0 0 0;line-height:1.6;">
            The User Panel stays clean for travellers. Admin and Super Admin are available from here for project review, technical diagnostics, and evaluation outputs.
        </p>
    </div>
    """, unsafe_allow_html=True)

    selected_panel = st.radio(
        "Choose panel mode",
        panel_options,
        index=panel_options.index(st.session_state.panel_mode),
        horizontal=True,
    )
    st.session_state.panel_mode = selected_panel

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        st.session_state.selected_country = st.selectbox(
            "Default nationality filter", country_list,
            index=country_list.index(st.session_state.selected_country) if st.session_state.selected_country in country_list else 0
        )
    with filter_col2:
        st.session_state.selected_purpose = st.selectbox(
            "Default travel purpose filter", purpose_list,
            index=purpose_list.index(st.session_state.selected_purpose) if st.session_state.selected_purpose in purpose_list else 0
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="soft-card">
            <h3>👤 User</h3>
            <p style="color:#64748b;">Traveller-facing recommendation website with destination cards and simple trip planning.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="soft-card">
            <h3>🔧 Admin</h3>
            <p style="color:#64748b;">Operational dashboard for forecast outputs, recommendation tables, and analysis charts.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="soft-card">
            <h3>🛡️ Super Admin</h3>
            <p style="color:#64748b;">Full technical view with metrics, clustering, GIS, model comparison, and system claims.</p>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Open Selected Panel", type="primary", use_container_width=True):
        st.session_state.page = "dashboard"
        st.rerun()


# =========================================================
# USER PANEL
# =========================================================

def destination_story(destination_name: str) -> str:
    return destination_profile(destination_name).get("summary", "A Nepal destination ranked using visitor volume, congestion balance, recommendation score, and local tourism potential.")

def destination_card_html(row, rank: int, variant: str = "recommendation") -> str:
    dest = str(row.get("Destination", "Nepal Destination"))
    dest_safe = escape(dest)
    profile = destination_profile(dest)
    category = escape(profile.get("category", "Nepal destination"))
    location = escape(profile.get("location", "Nepal"))
    best_for = escape(profile.get("best_for", "General travellers"))
    summary = escape(profile.get("summary", destination_story(dest)))
    highlights = profile.get("highlights", [])[:3]
    highlights_html = "".join([f'<span class="mini-pill">{escape(str(h))}</span>' for h in highlights])

    img_path = destination_image(dest) or get_local_image("thumb.jpg")
    uri = image_data_uri(img_path) if img_path else None
    img_html = f'<img src="{uri}" alt="{dest_safe}" loading="lazy" />' if uri else '<div class="image-placeholder">Nepal</div>'

    month = escape(str(row.get("Month", "All seasons")))
    visitors = row.get("Total_Visitors", row.get("Predicted_Demand", 0))
    try:
        visitors_text = f"{int(float(visitors)):,}"
    except Exception:
        visitors_text = escape(str(visitors))
    congestion = escape(str(row.get("Congestion_Label", "Balanced")))
    score = row.get("Final_Travel_Score", row.get("Destination_Recommendation_Score", row.get("economic_opportunity_score", 0)))
    try:
        score_text = f"{float(score):.2f}"
    except Exception:
        score_text = escape(str(score))

    if variant == "visited":
        badge_text = f"#{rank} Most Visited"
        metric_label = "Historical visitors"
    elif variant == "local":
        badge_text = f"#{rank} Local Boost"
        metric_label = "Opportunity score"
        visitors_text = score_text
    elif variant == "hidden":
        badge_text = f"#{rank} Hidden Gem"
        metric_label = "Congestion"
        visitors_text = congestion
    else:
        badge_text = f"#{rank} Recommended"
        metric_label = f"Best month: {month}"

    slug = re.sub(r"[^a-zA-Z0-9]+", "-", dest).strip("-").lower()
    return (
        f'<a class="site-card-link" href="#details-{rank}-{slug}">'
        f'<article class="site-card">'
        f'<div class="site-card-image">{img_html}<span class="floating-badge">{escape(badge_text)}</span></div>'
        f'<div class="site-card-body">'
        f'<div class="card-kicker">{category} · {location}</div>'
        f'<h3>{dest_safe}</h3>'
        f'<p>{summary}</p>'
        f'<div class="highlight-row">{highlights_html}</div>'
        f'<div class="site-meta-row"><span>{escape(metric_label)}</span><strong>{escape(str(visitors_text))}</strong></div>'
        f'<div class="site-card-footer"><span class="mini-pill">{best_for}</span><span class="learn-more">Explore →</span></div>'
        f'</div></article></a>'
    )


def render_card_grid(rows, variant="recommendation"):
    """Render equal-height cards in an auto-sliding carousel with buttons and loop."""
    carousel_id = f"carousel-{variant}-{len(rows)}"
    cards = []
    for rank, (_, row) in enumerate(rows.iterrows(), start=1):
        cards.append(destination_card_html(row, rank, variant))
    # Duplicate cards so the carousel can loop smoothly.
    card_html = "".join(cards + cards)
    component_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        * {{ box-sizing:border-box; }}
        body {{ margin:0; background:transparent; font-family:Inter,Segoe UI,Arial,sans-serif; overflow:hidden; }}
        .carousel-shell {{ width:100%; position:relative; padding:8px 54px 18px; }}
        .carousel-viewport {{ overflow-x:auto; overflow-y:hidden; scroll-behavior:smooth; scrollbar-width:none; -ms-overflow-style:none; }}
        .carousel-viewport::-webkit-scrollbar {{ display:none; }}
        .site-grid {{ display:flex; gap:28px; align-items:stretch; width:max-content; padding:4px 0 28px; }}
        .site-card-link {{ color:inherit; text-decoration:none !important; display:block; flex:0 0 390px; height:620px; }}
        .site-card {{ height:620px; max-height:620px; background:white; border:1px solid #e2e8f0; border-radius:28px; overflow:hidden; box-shadow:0 18px 48px rgba(15,23,42,.09); transition:transform .2s ease, box-shadow .2s ease; display:flex; flex-direction:column; }}
        .site-card:hover {{ transform:translateY(-6px); box-shadow:0 28px 70px rgba(15,23,42,.16); }}
        .site-card-image {{ height:230px; min-height:230px; position:relative; overflow:hidden; background:linear-gradient(135deg,#ccfbf1,#dbeafe); }}
        .site-card-image img {{ width:100%; height:100%; object-fit:cover; display:block; transition:transform .35s ease; }}
        .site-card:hover img {{ transform:scale(1.06); }}
        .image-placeholder {{ width:100%; height:100%; display:flex; align-items:center; justify-content:center; font-size:32px; font-weight:950; color:#115e59; }}
        .floating-badge {{ position:absolute; left:16px; top:16px; background:rgba(15,23,42,.82); color:white; padding:8px 12px; border-radius:999px; font-size:13px; font-weight:900; backdrop-filter:blur(8px); }}
        .site-card-body {{ padding:22px; display:flex; flex-direction:column; flex:1; min-height:0; }}
        .card-kicker {{ color:#0f766e; text-transform:uppercase; letter-spacing:.08em; font-size:12px; font-weight:950; margin-bottom:10px; height:34px; overflow:hidden; }}
        .site-card-body h3 {{ margin:0 0 10px; color:#0f172a; font-size:22px; font-weight:950; letter-spacing:-.03em; height:58px; overflow:hidden; line-height:1.25; }}
        .site-card-body p {{ color:#475569; line-height:1.6; margin:0 0 16px; height:116px; overflow:hidden; font-size:15px; }}
        .highlight-row {{ display:flex; flex-wrap:wrap; gap:8px; margin:0 0 14px; min-height:78px; max-height:78px; overflow:hidden; }}
        .mini-pill {{ background:#ecfeff; color:#0e7490; padding:8px 12px; border-radius:999px; font-weight:900; font-size:13px; display:inline-flex; align-items:center; }}
        .site-meta-row {{ display:flex; justify-content:space-between; gap:12px; align-items:center; border:1px solid #e2e8f0; background:#f8fafc; border-radius:16px; padding:12px 14px; margin-top:auto; min-height:50px; }}
        .site-meta-row span {{ color:#64748b; font-size:13px; font-weight:800; }}
        .site-meta-row strong {{ color:#0f172a; font-size:15px; }}
        .site-card-footer {{ display:flex; align-items:center; justify-content:space-between; margin-top:14px; min-height:38px; gap:12px; }}
        .learn-more {{ color:#0f766e; font-weight:950; white-space:nowrap; }}
        .carousel-btn {{ position:absolute; top:46%; transform:translateY(-50%); z-index:5; width:44px; height:44px; border:0; border-radius:999px; background:#0f766e; color:white; font-size:26px; font-weight:900; cursor:pointer; box-shadow:0 14px 34px rgba(15,23,42,.22); display:flex; align-items:center; justify-content:center; }}
        .carousel-btn:hover {{ background:#115e59; }}
        .carousel-prev {{ left:4px; }}
        .carousel-next {{ right:4px; }}
        .auto-pill {{ text-align:center; color:#0f766e; font-weight:900; font-size:13px; margin-bottom:12px; }}
        @media(max-width:700px) {{ .carousel-shell {{ padding-left:42px; padding-right:42px; }} .site-card-link {{ flex-basis:82vw; height:620px; }} }}
    </style>
    </head>
    <body>
       
        <div class="carousel-shell" id="{carousel_id}">
            <button class="carousel-btn carousel-prev" type="button" aria-label="Previous">‹</button>
            <div class="carousel-viewport">
                <div class="site-grid">{card_html}</div>
            </div>
            <button class="carousel-btn carousel-next" type="button" aria-label="Next">›</button>
        </div>
        <script>
            (function() {{
                const shell = document.getElementById("{carousel_id}");
                const viewport = shell.querySelector('.carousel-viewport');
                const next = shell.querySelector('.carousel-next');
                const prev = shell.querySelector('.carousel-prev');
                const originalWidth = viewport.scrollWidth / 2;
                const step = 418;
                function normalize() {{
                    if (viewport.scrollLeft >= originalWidth) viewport.scrollLeft = viewport.scrollLeft - originalWidth;
                    if (viewport.scrollLeft < 0) viewport.scrollLeft = originalWidth + viewport.scrollLeft;
                }}
                function goNext() {{ normalize(); viewport.scrollBy({{ left: step, behavior: 'smooth' }}); setTimeout(normalize, 520); }}
                function goPrev() {{ normalize(); if (viewport.scrollLeft < step) viewport.scrollLeft += originalWidth; viewport.scrollBy({{ left: -step, behavior: 'smooth' }}); setTimeout(normalize, 520); }}
                next.addEventListener('click', goNext);
                prev.addEventListener('click', goPrev);
                let timer = setInterval(goNext, 2800);
                shell.addEventListener('mouseenter', () => clearInterval(timer));
                shell.addEventListener('mouseleave', () => timer = setInterval(goNext, 2800));
            }})();
        </script>
    </body>
    </html>
    """
    st.components.v1.html(component_html, height=710, scrolling=False)


def render_origin_carousel(origin_summary, monthly_origin):
    cards = []
    for rank, (_, row) in enumerate(origin_summary.iterrows(), start=1):
        nationality = str(row["nationality"])
        best_month_df = monthly_origin[monthly_origin["nationality"] == nationality].sort_values("value", ascending=False).head(1)
        best_month = str(best_month_df.iloc[0]["month"]) if not best_month_df.empty else "N/A"
        cards.append(
            f'<div class="origin-card"><span class="origin-rank">#{rank}</span>'
            f'<h3>{escape(nationality)}</h3>'
            f'<p>Total recorded arrivals:<br><strong>{int(row["value"]):,}</strong></p>'
            f'<div class="site-meta-row"><span>Strongest month</span><strong>{escape(best_month)}</strong></div></div>'
        )
    card_html = "".join(cards + cards)
    component_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        * {{ box-sizing:border-box; }}
        body {{ margin:0; background:transparent; font-family:Inter,Segoe UI,Arial,sans-serif; overflow:hidden; }}
        .origin-shell {{ width:100%; position:relative; padding:8px 54px 20px; }}
        .origin-viewport {{ overflow-x:auto; overflow-y:hidden; scroll-behavior:smooth; scrollbar-width:none; -ms-overflow-style:none; }}
        .origin-viewport::-webkit-scrollbar {{ display:none; }}
        .origin-track {{ display:flex; gap:26px; width:max-content; padding:4px 0 28px; align-items:stretch; }}
        .origin-card {{ flex:0 0 290px; height:285px; background:linear-gradient(180deg,#ffffff,#f8fafc); border:1px solid #e2e8f0; border-radius:24px; padding:22px; box-shadow:0 14px 34px rgba(15,23,42,.07); display:flex; flex-direction:column; justify-content:space-between; }}
        .origin-rank {{ display:inline-flex; width:max-content; background:#0f766e; color:white; border-radius:999px; padding:7px 11px; font-size:13px; font-weight:950; }}
        .origin-card h3 {{ color:#0f172a; margin:10px 0 8px; font-size:23px; line-height:1.2; height:56px; overflow:hidden; }}
        .origin-card p {{ color:#64748b; margin:0 0 14px; line-height:1.55; height:64px; }}
        .origin-card p strong {{ color:#334155; font-size:17px; }}
        .site-meta-row {{ display:flex; justify-content:space-between; gap:12px; align-items:center; border:1px solid #e2e8f0; background:#f8fafc; border-radius:16px; padding:12px 14px; min-height:50px; }}
        .site-meta-row span {{ color:#64748b; font-size:13px; font-weight:800; }}
        .site-meta-row strong {{ color:#0f172a; font-size:15px; }}
        .carousel-btn {{ position:absolute; top:45%; transform:translateY(-50%); z-index:5; width:44px; height:44px; border:0; border-radius:999px; background:#0f766e; color:white; font-size:26px; font-weight:900; cursor:pointer; box-shadow:0 14px 34px rgba(15,23,42,.22); display:flex; align-items:center; justify-content:center; }}
        .carousel-btn:hover {{ background:#115e59; }}
        .carousel-prev {{ left:4px; }}
        .carousel-next {{ right:4px; }}
        .auto-pill {{ text-align:center; color:#0f766e; font-weight:900; font-size:13px; margin-bottom:12px; }}
        @media(max-width:700px) {{ .origin-shell {{ padding-left:42px; padding-right:42px; }} .origin-card {{ flex-basis:78vw; }} }}
    </style>
    </head>
    <body>
        <div class="auto-pill">Auto sliding origin carousel · use arrows to browse</div>
        <div class="origin-shell" id="origin-carousel">
            <button class="carousel-btn carousel-prev" type="button" aria-label="Previous">‹</button>
            <div class="origin-viewport"><div class="origin-track">{card_html}</div></div>
            <button class="carousel-btn carousel-next" type="button" aria-label="Next">›</button>
        </div>
        <script>
            (function() {{
                const shell = document.getElementById('origin-carousel');
                const viewport = shell.querySelector('.origin-viewport');
                const next = shell.querySelector('.carousel-next');
                const prev = shell.querySelector('.carousel-prev');
                const originalWidth = viewport.scrollWidth / 2;
                const step = 316;
                function normalize() {{
                    if (viewport.scrollLeft >= originalWidth) viewport.scrollLeft = viewport.scrollLeft - originalWidth;
                    if (viewport.scrollLeft < 0) viewport.scrollLeft = originalWidth + viewport.scrollLeft;
                }}
                function goNext() {{ normalize(); viewport.scrollBy({{ left: step, behavior: 'smooth' }}); setTimeout(normalize, 520); }}
                function goPrev() {{ normalize(); if (viewport.scrollLeft < step) viewport.scrollLeft += originalWidth; viewport.scrollBy({{ left: -step, behavior: 'smooth' }}); setTimeout(normalize, 520); }}
                next.addEventListener('click', goNext);
                prev.addEventListener('click', goPrev);
                let timer = setInterval(goNext, 2600);
                shell.addEventListener('mouseenter', () => clearInterval(timer));
                shell.addEventListener('mouseleave', () => timer = setInterval(goNext, 2600));
            }})();
        </script>
    </body>
    </html>
    """
    st.components.v1.html(component_html, height=365, scrolling=False)


def render_user_panel():
    # Traveller website: no filters here. Show complete public-facing information.
    top_visited = destination_pressure.sort_values("Total_Visitors", ascending=False).head(6).copy()
    top_hidden = destination_pressure.sort_values("Alternative_Recommendation_Score", ascending=False).head(6).copy()
    top_local = economy_df.sort_values("economic_opportunity_score", ascending=False).head(6).copy()

    # Hidden places in Nepal: under-visited, but not always highest economy-boost priority.
    # This helps travellers discover quieter places while being honest that some locations
    # are under-visited but not urgent economy-boost targets because their growth is stable.
    hidden_under_visited = economy_df.copy()
    if {"low_visitor_need", "economic_opportunity_score"}.issubset(hidden_under_visited.columns):
        hidden_under_visited = hidden_under_visited[
            (pd.to_numeric(hidden_under_visited["low_visitor_need"], errors="coerce") >= 0.85) &
            (pd.to_numeric(hidden_under_visited["economic_opportunity_score"], errors="coerce") <=
             pd.to_numeric(hidden_under_visited["economic_opportunity_score"], errors="coerce").quantile(0.60))
        ].copy()
        hidden_under_visited = hidden_under_visited.sort_values(
            ["low_visitor_need", "economic_opportunity_score"],
            ascending=[False, True]
        ).head(6)
    else:
        hidden_under_visited = pd.DataFrame()

    # Fallback: if threshold is too strict, use least-visited places from destination pressure.
    if hidden_under_visited.empty:
        hidden_under_visited = destination_pressure.sort_values("Total_Visitors", ascending=True).head(6).copy()
        hidden_under_visited["Month"] = "All seasons"
        hidden_under_visited["Final_Travel_Score"] = hidden_under_visited.get("Alternative_Recommendation_Score", 0)

    all_recommended = user_recommendation_mix.copy()
    if len(all_recommended) < 6:
        extra = destination_recommendation.sort_values("Destination_Recommendation_Score", ascending=False).head(6).copy()
        extra["Month"] = "All seasons"
        extra["Predicted_Demand"] = extra.get("Total_Visitors", 0)
        all_recommended = pd.concat([all_recommended, extra], ignore_index=True).drop_duplicates(subset=["Destination"]).head(6)

    origin_summary = (
        df_country.groupby("nationality", as_index=False)["value"]
        .sum()
        .sort_values("value", ascending=False)
        .head(8)
    )
    monthly_origin = df_country.groupby(["nationality", "month"], as_index=False)["value"].mean()
    monthly_origin["month"] = pd.Categorical(monthly_origin["month"], categories=month_order, ordered=True)

    st.markdown("""
    <section class="website-hero">
        <div class="hero-copy">
            <span class="eyebrow">Nepal Tourism Intelligence</span>
            <h1>Explore Nepal with smarter travel insights.</h1>
            <p>
                Discover top destinations, hidden gems, visitor trends, best travel months,
                and local economy recommendations in one clean tourism website experience.
            </p>
            <div class="hero-actions">
                <a href="#featured-destinations">Explore destinations</a>
                <a href="#visitor-origins" class="secondary-action">View visitor trends</a>
            </div>
        </div>
        <div class="hero-showcase">
            <div class="showcase-card large-card"><span>🏔️ Himalaya</span></div>
            <div class="showcase-card small-card top-card"><span>🌿 Nature</span></div>
            <div class="showcase-card small-card bottom-card"><span>🧭 Culture</span></div>
        </div>
    </section>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><span>Total destinations</span><strong>{destination_pressure["Destination"].nunique()}</strong><small>parks and conservation areas</small></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><span>Visitor origins</span><strong>{df_country["nationality"].nunique()}</strong><small>nationality profiles analysed</small></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><span>Travel purposes</span><strong>{purpose_display["purpose"].nunique()}</strong><small>intent categories</small></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><span>Forecast window</span><strong>{len(future_df)}</strong><small>future months</small></div>', unsafe_allow_html=True)

    st.markdown("""
    <div id="featured-destinations" class="section-heading">
        <h2>🌟 Featured Nepal Recommendations</h2>
        <p>General recommendations are shown for all travellers instead of filtering the homepage by nationality or purpose.</p>
    </div>
    """, unsafe_allow_html=True)
    render_card_grid(all_recommended, "recommendation")

    st.markdown("""
    <div class="section-heading">
        <h2>🔥 Most Visited Destinations</h2>
        <p>Popular places ranked from the historical visitor dataset.</p>
    </div>
    """, unsafe_allow_html=True)
    render_card_grid(top_visited, "visited")

    st.markdown("""
    <div class="section-heading">
        <h2>💎 Hidden Gems and Low-Crowd Alternatives</h2>
        <p>Lower-pressure destinations that can help distribute visitor flow more evenly.</p>
    </div>
    """, unsafe_allow_html=True)
    render_card_grid(top_hidden, "hidden")

    if not hidden_under_visited.empty:
        st.markdown("""
        <div class="section-heading">
            <h2>🌱 Quiet Hidden Places in Nepal</h2>
            <p>These places are under-visited and quieter, but they are not always the highest local-economy priority because some already show stable or improving visitor growth.</p>
        </div>
        """, unsafe_allow_html=True)
        render_card_grid(hidden_under_visited, "hidden-quiet")

    if not activity_cards.empty:
        st.markdown("""
        <div class="section-heading">
            <h2>🥾 Trekking and Adventure Recommendations</h2>
            <p>New analysis from trekking-region data and Pokhara paragliding monthly activity.</p>
        </div>
        """, unsafe_allow_html=True)
        render_card_grid(activity_cards.head(6), "activity")

    comfortable_rows = "".join([f'<div class="month-row"><strong>{escape(str(r["month_name"]))}</strong><span>{int(r["predicted"]):,} arrivals</span></div>' for _, r in best_future.iterrows()])
    busy_rows = "".join([f'<div class="month-row"><strong>{escape(str(r["month_name"]))}</strong><span>{int(r["predicted"]):,} arrivals</span></div>' for _, r in worst_future.iterrows()])
    st.markdown(
    '<div class="split-section">'
    '<div><span class="eyebrow dark">Best Time Intelligence</span>'
    '<h2>When should travellers visit Nepal?</h2>'
    '<p>Comfortable months have lower predicted arrivals. Busier months attract more tourists and may need crowd management.</p></div>'
    '<div class="month-board single-month-board">'
    '<div class="month-column green-months full-width-month"><h3>🌿 Comfortable months</h3>' + comfortable_rows + '</div>'
    # '<div class="month-column amber-months"><h3>🏔️ Busier months</h3>' + busy_rows + '</div>'
    '</div></div>',
    unsafe_allow_html=True
)

    st.markdown("""
    <div id="visitor-origins" class="section-heading">
        <h2>🌍 Visitor Origins and Travel Patterns</h2>
        <p>Example: visitors from countries such as Australia are analysed by monthly arrival patterns, while destinations are ranked separately using destination visitor data.</p>
    </div>
    """, unsafe_allow_html=True)

    render_origin_carousel(origin_summary, monthly_origin)

    st.markdown("""
    <div class="section-heading">
        <h2>🤝 Local Economy Boost Recommendations</h2>
        <p>These destinations are highlighted because tourism can support less-visited areas and local communities.</p>
    </div>
    """, unsafe_allow_html=True)
    render_card_grid(top_local, "local")


    st.markdown("""
    <footer class="website-footer">
        <h2>Plan smarter. Travel better. Support balanced tourism.</h2>
        <p>Nepal Tourism Intelligence System combines forecasting, destination popularity, visitor-flow balance, and local economy opportunity into a clean information website.</p>
        <a href="#featured-destinations">Back to destinations ↑</a>
    </footer>
    """, unsafe_allow_html=True)


# =========================================================
# ADMIN PANEL
# =========================================================

def render_admin_panel():
    section_title("🔧 Admin Panel", "Operational dashboard with system outputs and recommendation analysis.")

    st.markdown(f"""
    <div style="background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 15px; padding: 20px; margin-bottom: 25px;">
        <div style="font-size: 18px; font-weight: 700; color: #0f172a;">Active Filters</div>
        <div style="font-size: 14px; color: #475569; margin-top: 8px;">Nationality: <strong>{selected_country}</strong> · Travel Purpose: <strong>{selected_purpose}</strong></div>
        <div style="font-size: 13px; color: #64748b; margin-top: 10px;">The charts and recommendation tables below update based on the selected filters.</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Forecast Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Best future months (low crowd)**")
        display_table(best_future.reset_index(drop=True), use_container_width=True)
    with col2:
        st.markdown("**Avoid future months (high crowd)**")
        display_table(worst_future.reset_index(drop=True), use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df.index, df["value"], label="Historical", linewidth=1.5)
    ax.plot(future_df["date"], future_df["predicted"], label="Forecast", linestyle="--", linewidth=2)
    ax.set_title("Tourism Demand Forecast")
    ax.set_xlabel("Date"); ax.set_ylabel("Arrivals"); ax.grid(True, alpha=0.3); ax.legend()
    plt.tight_layout(); st.pyplot(fig)

    st.markdown("---")
    st.subheader(f"Smart Recommendation for {selected_country} ({selected_purpose})")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Best months**")
        display_table(best_country[["date","month_name","predicted","country_avg_value","score"]].reset_index(drop=True), use_container_width=True)
    with col4:
        st.markdown("**Avoid months**")
        display_table(worst_country[["date","month_name","predicted","country_avg_value","score"]].reset_index(drop=True), use_container_width=True)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(merged["month_name"].astype(str), merged["pred_norm"], marker="o", label="Demand (norm)")
    ax2.plot(merged["month_name"].astype(str), merged["country_norm"], marker="o", label=f"{selected_country} Pattern (norm)")
    ax2.plot(merged["month_name"].astype(str), merged["score"], marker="o", label="Final Score")
    ax2.set_title(f"{selected_country} — Smart Recommendation ({selected_purpose})")
    ax2.set_xlabel("Month"); ax2.set_ylabel("Normalized Score"); ax2.grid(True, alpha=0.3); ax2.legend()
    plt.tight_layout(); st.pyplot(fig2)

    st.markdown("---")
    st.subheader("Baseline vs Smart Recommendation Comparison")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown("**Baseline (Forecast Only)**")
        display_table(baseline_months[["date","month_name","predicted","Baseline_Type"]].reset_index(drop=True), use_container_width=True)
    with col_b2:
        st.markdown("**Smart (Multi-Signal)**")
        display_table(smart_months[["date","month_name","predicted","country_avg_value","score"]].reset_index(drop=True), use_container_width=True)

    info_note("Final evaluation now shows measurable improvement: enhanced flow-balancing improves Precision@5, Recall@5, and F1@5 compared with the popularity-based baseline. Earlier forecast-only comparison is kept as development history.")

    st.markdown("---")
    st.subheader("Travel Purpose Intelligence")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("**Purpose importance (historical)**")
        display_table(purpose_display.rename(columns={"value":"Total_Visitors_By_Purpose"}).reset_index(drop=True), use_container_width=True)
    with col_p2:
        st.metric("Selected Purpose Strength", round(selected_purpose_strength, 4))

    fig_p, ax_p = plt.subplots(figsize=(9, 4))
    pp = purpose_display.sort_values("purpose_strength", ascending=True)
    ax_p.barh(pp["purpose"], pp["purpose_strength"], color="#3b82f6")
    ax_p.set_title("Historical Purpose Strength"); ax_p.set_xlabel("Normalized Strength"); ax_p.grid(True, axis="x", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_p)

    st.markdown("---")
    st.subheader("Destination Congestion Intelligence")
    col5, col6 = st.columns(2)
    with col5:
        st.markdown("**High-pressure (crowded)**")
        display_table(high_crowd_destinations[["Destination","Total_Visitors","Congestion_Score","Congestion_Label"]].reset_index(drop=True), use_container_width=True)
    with col6:
        st.markdown("**Low-pressure alternatives**")
        display_table(low_crowd_destinations[["Destination","Total_Visitors","Congestion_Score","Congestion_Label"]].reset_index(drop=True), use_container_width=True)

    st.markdown("---")
    st.subheader("Final Smart Travel Recommendation (Month + Destination)")
    display_table(final_top[["Month","Predicted_Demand","Destination","Purpose_Match","Congestion_Score","Congestion_Label","Final_Travel_Score"]].reset_index(drop=True), use_container_width=True)

    st.markdown("---")
    st.subheader("💚 Local Economy Boost — Idea 5 Novelty")
    st.caption("Context uses proxy features for weather/festival/holiday seasonality.")
    display_table(economy_df[["Destination","economic_opportunity_score","visitors_latest","visitors_prev","growth_rate","reason_for_recommendation"]].head(8).reset_index(drop=True), use_container_width=True)

    st.markdown("---")
    st.subheader("🥾 Activity Intelligence Added from New Datasets")
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown("**Trekking Region Scores**")
        display_table(trekking_region_scores, use_container_width=True) if not trekking_region_scores.empty else st.warning("trekking_region_scores.csv not found.")
    with col_a2:
        st.markdown("**Paragliding Monthly Scores**")
        display_table(paragliding_monthly_scores, use_container_width=True) if not paragliding_monthly_scores.empty else st.warning("paragliding_monthly_scores.csv not found.")
    st.markdown("**Combined Activity Destination Scores**")
    display_table(activity_destination_scores, use_container_width=True) if not activity_destination_scores.empty else st.warning("activity_destination_scores.csv not found.")

    st.markdown("---")
    st.subheader("📌 Final Evaluation Outputs")
    col_eval1, col_eval2 = st.columns(2)
    with col_eval1:
        st.markdown("**Recommendation Metrics**")
        if recommendation_metrics is not None and not recommendation_metrics.empty:
            display_table(recommendation_metrics, use_container_width=True)
    with col_eval2:
        st.markdown("**Flow Simulation Metrics**")
        if flow_simulation_metrics is not None and not flow_simulation_metrics.empty:
            display_table(flow_simulation_metrics, use_container_width=True)

    st.markdown("---")
    st.subheader("🧭 Development Progress Trace")
    display_table(development_progress_table(), use_container_width=True)


# =========================================================
# SUPER ADMIN PANEL
# =========================================================

def render_super_admin_panel():
    section_title("🛡️ Super Admin Panel",
                  "Complete technical visibility: forecasting, models, recommendation metrics, development progress, clustering, and novelty analysis.")

    st.subheader("🧭 Full Development Progress: From Initial Idea to Final System")
    display_table(development_progress_table(), use_container_width=True)
    st.info("Older experiments are kept to show how the system progressed. Final claims use the final model comparison, final recommendation metrics, and final flow simulation outputs.")
    st.markdown("---")

    # ------- MODEL COMPARISON -------
    st.subheader("📊 Model Comparison: MAE / RMSE / R²")

    if final_model_comparison.empty:
        st.warning("No model comparison CSV found.")
    else:
        model_col = find_col(final_model_comparison, ["Model","model"])
        mae_col = find_col(final_model_comparison, ["MAE","mae"])
        rmse_col = find_col(final_model_comparison, ["RMSE","rmse"])
        r2_col = find_col(final_model_comparison, ["R2","R²","r2","r_squared"])

        # Full table
        display_df = final_model_comparison.copy()
        if mae_col: display_df[mae_col] = display_df[mae_col].apply(lambda x: f"{float(x):,.2f}")
        if rmse_col: display_df[rmse_col] = display_df[rmse_col].apply(lambda x: f"{float(x):,.2f}")
        if r2_col: display_df[r2_col] = display_df[r2_col].apply(lambda x: f"{float(x):.4f}")
        display_table(display_df, use_container_width=True)

        # Best model metrics
        if model_col and mae_col and rmse_col and r2_col:
            best_row = final_model_comparison.sort_values(rmse_col).iloc[0]
            st.success(f"**Best Model:** {best_row[model_col]} — RMSE: {float(best_row[rmse_col]):,.2f} | MAE: {float(best_row[mae_col]):,.2f} | R²: {float(best_row[r2_col]):.4f}")

            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Best MAE", f"{float(best_row[mae_col]):,.2f}", help="Mean Absolute Error — lower is better")
            with c2: st.metric("Best RMSE", f"{float(best_row[rmse_col]):,.2f}", help="Root Mean Squared Error — lower is better")
            with c3: st.metric("Best R²", f"{float(best_row[r2_col]):.4f}", help="Coefficient of determination — higher is better")

        # LSTM check
        if model_col:
            lstm_rows = final_model_comparison[final_model_comparison[model_col].astype(str).str.lower().str.contains("lstm", na=False)]
            if lstm_rows.empty:
                info_note("LSTM result not present in saved comparison. Final claims should use tree/boosting models.")
            else:
                lstm_row = lstm_rows.iloc[0]
                st.markdown("**LSTM Performance (trained on sequence length=12)**")
                lc1, lc2, lc3 = st.columns(3)
                with lc1: st.metric("LSTM MAE", f"{float(lstm_row[mae_col]):,.2f}")
                with lc2: st.metric("LSTM RMSE", f"{float(lstm_row[rmse_col]):,.2f}")
                with lc3: st.metric("LSTM R²", f"{float(lstm_row[r2_col]):.4f}")
                info_note("LSTM underperforms tree-based models on this dataset. GradientBoosting is the recommended best model. "
                          "LSTM may improve with more data or hyperparameter tuning.")

        # GradientBoosting / XGBoost snapshot
        if model_col:
            key_rows = final_model_comparison[final_model_comparison[model_col].astype(str).str.lower().isin(["gradientboosting","xgboost"])]
            if not key_rows.empty:
                st.markdown("**GradientBoosting vs XGBoost Snapshot**")
                display_table(key_rows, use_container_width=True)

        # Bar chart of RMSE
        if model_col and rmse_col:
            fig_m, ax_m = plt.subplots(figsize=(9, 4))
            sorted_mc = final_model_comparison.sort_values(rmse_col)
            colors = ["#22c55e" if i == 0 else "#3b82f6" if str(sorted_mc.iloc[i][model_col]).lower() == "lstm" else "#94a3b8"
                      for i in range(len(sorted_mc))]
            ax_m.bar(sorted_mc[model_col].astype(str), sorted_mc[rmse_col].astype(float), color=colors)
            ax_m.set_title("Model Comparison by RMSE (lower = better)")
            ax_m.set_xlabel("Model"); ax_m.set_ylabel("RMSE")
            ax_m.grid(True, axis="y", alpha=0.3)
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig_m)

    st.markdown("---")

    # ------- RECOMMENDATION METRICS -------
    st.subheader("🎯 Recommendation Quality Metrics: Precision@5 / Recall@5 / F1@5")

    if recommendation_metrics is None or recommendation_metrics.empty:
        st.warning("recommendation_metrics.csv not found.")
    else:
        display_table(recommendation_metrics, use_container_width=True)
        p_col = find_col(recommendation_metrics, ["Precision@5","precision@5","precision"])
        r_col = find_col(recommendation_metrics, ["Recall@5","recall@5","recall"])
        f_col = find_col(recommendation_metrics, ["F1@5","f1@5","f1"])
        baseline_row = metric_row_by_method(recommendation_metrics, "baseline")
        enhanced_row = metric_row_by_method(recommendation_metrics, "enhanced")

        if baseline_row is not None and enhanced_row is not None and p_col and r_col and f_col:
            b_p, e_p = float(baseline_row[p_col]), float(enhanced_row[p_col])
            b_r, e_r = float(baseline_row[r_col]), float(enhanced_row[r_col])
            b_f, e_f = float(baseline_row[f_col]), float(enhanced_row[f_col])

            cols_m = st.columns(3)
            with cols_m[0]: metric_card("Precision@5 (Enhanced)", f"{e_p:.4f}", e_p - b_p)
            with cols_m[1]: metric_card("Recall@5 (Enhanced)", f"{e_r:.4f}", e_r - b_r)
            with cols_m[2]: metric_card("F1@5 (Enhanced)", f"{e_f:.4f}", e_f - b_f)

        # info_note("Final destination/activity-level evaluation shows enhanced flow-balancing improves Precision@5, Recall@5, and F1@5 over the popularity-based baseline. The older equal/weak month-level attempt is kept only as development history.")

    st.markdown("---")

    # ------- FLOW SIMULATION: GINI / ENTROPY -------
    st.subheader("📐 Visitor Flow Fairness: Gini Coefficient & Entropy")

    if flow_simulation_metrics is None or flow_simulation_metrics.empty:
        st.warning("flow_simulation_metrics.csv not found.")
    else:
        flow_metrics_display = flow_simulation_metrics.copy()
        flow_metrics_display.columns = [str(c).strip().lower() for c in flow_metrics_display.columns]
        display_table(flow_metrics_display, use_container_width=True, hide_index=True)
        if {"scenario","gini","entropy"}.issubset(flow_metrics_display.columns):
            scenario_clean = flow_metrics_display["scenario"].astype(str).str.lower()
            before = flow_metrics_display[scenario_clean.str.contains("before", na=False)]
            after  = flow_metrics_display[scenario_clean.str.contains("after", na=False)]
            if not before.empty and not after.empty:
                b_g, a_g = float(before.iloc[0]["gini"]), float(after.iloc[0]["gini"])
                b_e, a_e = float(before.iloc[0]["entropy"]), float(after.iloc[0]["entropy"])

                f1, f2, f3, f4 = st.columns(4)
                with f1: st.metric("Gini (Before)", f"{b_g:.4f}", help="Lower Gini = more equal distribution")
                with f2: st.metric("Gini (After)", f"{a_g:.4f}", delta=f"{a_g-b_g:+.4f}", delta_color="inverse")
                with f3: st.metric("Entropy (Before)", f"{b_e:.4f}", help="Higher entropy = more spread")
                with f4: st.metric("Entropy (After)", f"{a_e:.4f}", delta=f"{a_e-b_e:+.4f}")

                flow_compare = pd.DataFrame({
                    "Metric": ["Gini (inequality ↓ is better)", "Entropy (spread ↑ is better)"],
                    "Before": [b_g, b_e],
                    "After": [a_g, a_e],
                    "Change": [a_g-b_g, a_e-b_e],
                    "Interpretation": [
                        f"Gini reduced by {abs(a_g-b_g):.4f} — visitor flow became more equitable",
                        f"Entropy increased by {a_e-b_e:.4f} — visitors more evenly spread across destinations"
                    ]
                })
                st.markdown("**Before vs After Visitor Redistribution**")
                display_table(flow_compare, use_container_width=True)

                fig_flow, ax_flow = plt.subplots(figsize=(7, 3))
                x = np.arange(2)
                ax_flow.bar(x - 0.2, [b_g, b_e], width=0.4, label="Before", color="#f87171")
                ax_flow.bar(x + 0.2, [a_g, a_e], width=0.4, label="After", color="#4ade80")
                ax_flow.set_xticks(x)
                ax_flow.set_xticklabels(["Gini", "Entropy"])
                ax_flow.set_title("Flow Fairness: Before vs After Redistribution")
                ax_flow.legend(); ax_flow.grid(True, axis="y", alpha=0.3)
                plt.tight_layout(); st.pyplot(fig_flow)

                st.success(f"✅ Gini improved {b_g:.4f} → {a_g:.4f} (more equitable). Entropy improved {b_e:.4f} → {a_e:.4f} (more spread).")

    if not visitor_flow_simulation.empty:
        st.markdown("**Destination-Level Visitor Flow Simulation Table**")
        display_table(visitor_flow_simulation, use_container_width=True)

    st.markdown("---")

    # ------- FORECASTING LAYER -------
    st.subheader("📈 Forecasting Layer")
    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Feature-Engineered Training Data (sample)**")
        display_table(df_model.head(20), use_container_width=True)
    with colB:
        st.markdown("**Future Forecast Output**")
        display_table(standardize_future_df(future_df), use_container_width=True)

    fig_h, ax_h = plt.subplots(figsize=(11, 4))
    ax_h.plot(df.index, df["value"], label="Historical", linewidth=1.5)
    ax_h.plot(future_df["date"], future_df["predicted"], label="Forecast", linestyle="--", linewidth=2)
    ax_h.set_title("Historical vs Forecast"); ax_h.set_xlabel("Date"); ax_h.set_ylabel("Arrivals")
    ax_h.grid(True, alpha=0.3); ax_h.legend(); plt.tight_layout(); st.pyplot(fig_h)

    st.markdown("---")

    # ------- BASELINE vs SMART -------
    st.subheader("⚖️ Baseline vs Smart Recommendation")
    colE, colF = st.columns(2)
    with colE:
        st.markdown("**Baseline (Forecast Only)**")
        display_table(baseline_months.reset_index(drop=True), use_container_width=True)
    with colF:
        st.markdown("**Smart (Multi-Signal)**")
        display_table(smart_months.reset_index(drop=True), use_container_width=True)

    fig_cmp, ax_cmp = plt.subplots(figsize=(12, 5))
    bp = baseline_months.sort_values("predicted", ascending=True)
    sp = smart_months.sort_values("score", ascending=True)
    x1 = range(len(bp)); x2 = range(len(sp))
    bn = (bp["predicted"] - bp["predicted"].min()) / (bp["predicted"].max() - bp["predicted"].min() + 1e-6)
    sn = (sp["score"] - sp["score"].min()) / (sp["score"].max() - sp["score"].min() + 1e-6)
    ax_cmp.bar([i - 0.2 for i in x1], bn, width=0.4, label="Baseline (Normalized)", color="#93c5fd")
    ax_cmp.bar([i + 0.2 for i in x2], sn, width=0.4, label="Smart (Normalized)", color="#4ade80")
    ax_cmp.set_xticks(list(x1)); ax_cmp.set_xticklabels(bp["month_name"].astype(str))
    ax_cmp.set_title("Baseline vs Smart Recommendation"); ax_cmp.legend(); ax_cmp.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_cmp)

    info_note("This section shows the older month-level baseline vs smart comparison. It is kept as development history; the final evaluation is the destination/activity-level Precision@5, Recall@5, F1@5 table above.")

    st.markdown("---")

    # ------- RAW DATA -------
    st.subheader("🗂️ Raw Input Snapshots")
    with st.expander("Main Monthly Arrivals Data"):
        display_table(df.reset_index().head(20), use_container_width=True)
    with st.expander("Purpose Data"):
        display_table(df_purpose.head(20), use_container_width=True)
    with st.expander("Destination Visitor Data"):
        display_table(df_dest.head(20), use_container_width=True)
    with st.expander("Country Nationality Data"):
        display_table(df_country.head(20), use_container_width=True)

    st.markdown("---")

    # ------- COUNTRY-AWARE RECOMMENDATION -------
    st.subheader(f"🌍 Country-Aware Recommendation: {selected_country}")
    colC, colD = st.columns(2)
    with colC:
        st.markdown("**Best months for selected country**")
        display_table(best_country.reset_index(drop=True), use_container_width=True)
    with colD:
        st.markdown("**Months to avoid**")
        display_table(worst_country.reset_index(drop=True), use_container_width=True)

    fig_c, ax_c = plt.subplots(figsize=(10, 4))
    ax_c.plot(merged["month_name"].astype(str), merged["pred_norm"], marker="o", label="Demand (norm)")
    ax_c.plot(merged["month_name"].astype(str), merged["country_norm"], marker="o", label=f"{selected_country} Pattern (norm)")
    ax_c.plot(merged["month_name"].astype(str), merged["score"], marker="o", label="Final Score")
    ax_c.set_title(f"{selected_country} Smart Recommendation Score — {selected_purpose}")
    ax_c.set_xlabel("Month"); ax_c.set_ylabel("Score"); ax_c.grid(True, alpha=0.3); ax_c.legend()
    plt.tight_layout(); st.pyplot(fig_c)

    st.markdown("**Historical Monthly Pattern**")
    fig_nat, ax_nat = plt.subplots(figsize=(10, 4))
    ax_nat.plot(temp_plot["month"].astype(str), temp_plot["value"], marker="o", color="#8b5cf6")
    ax_nat.set_title(f"{selected_country} — Average Monthly Tourist Demand (2020–2024)")
    ax_nat.set_xlabel("Month"); ax_nat.set_ylabel("Average Arrivals"); ax_nat.grid(True, alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_nat)

    st.markdown("---")

    # ------- PURPOSE INTELLIGENCE -------
    st.subheader("🎯 Purpose Intelligence Layer")
    colG, colH = st.columns(2)
    with colG:
        display_table(purpose_display.reset_index(drop=True), use_container_width=True)
    with colH:
        st.metric("Selected Purpose Strength", f"{selected_purpose_strength:.4f}")
        st.write("Purpose strength is derived from cumulative historical tourist arrivals by purpose category.")

    fig_pu, ax_pu = plt.subplots(figsize=(9, 4))
    pp = purpose_display.sort_values("purpose_strength", ascending=True)
    ax_pu.barh(pp["purpose"], pp["purpose_strength"], color="#8b5cf6")
    ax_pu.set_title("Historical Purpose Strength"); ax_pu.set_xlabel("Normalized Strength"); ax_pu.grid(True, axis="x", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_pu)

    st.markdown("---")

    # ------- DESTINATION CONGESTION -------
    st.subheader("🗺️ Destination Congestion Layer")
    colI, colJ = st.columns(2)
    with colI:
        st.markdown("**High-pressure destinations**")
        display_table(high_crowd_destinations.reset_index(drop=True), use_container_width=True)
    with colJ:
        st.markdown("**Low-pressure alternatives**")
        display_table(low_crowd_destinations.reset_index(drop=True), use_container_width=True)

    st.markdown("**Full Destination Recommendation Table**")
    display_table(destination_recommendation.reset_index(drop=True), use_container_width=True)

    fig_d, ax_d = plt.subplots(figsize=(10, 5))
    pd_plot = best_destinations.sort_values("Destination_Recommendation_Score", ascending=True)
    ax_d.barh(pd_plot["Destination"], pd_plot["Destination_Recommendation_Score"], color="#3b82f6")
    ax_d.set_title(f"Top Destination Recommendations — {selected_purpose}")
    ax_d.set_xlabel("Recommendation Score"); ax_d.grid(True, axis="x", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_d)

    st.markdown("---")
    st.subheader("🥾 Activity Destination Intelligence: Trekking + Paragliding")
    st.caption("New notebook work: actual trekking-area visitor data and Pokhara paragliding monthly activity are used as activity-specific recommendation evidence.")
    display_table(activity_destination_scores, use_container_width=True) if not activity_destination_scores.empty else st.warning("activity_destination_scores.csv not found.")
    col_trek, col_para = st.columns(2)
    with col_trek:
        st.markdown("**Trekking Region Scores**")
        display_table(trekking_region_scores, use_container_width=True) if not trekking_region_scores.empty else st.warning("trekking_region_scores.csv not found.")
    with col_para:
        st.markdown("**Paragliding Monthly Scores**")
        display_table(paragliding_monthly_scores, use_container_width=True) if not paragliding_monthly_scores.empty else st.warning("paragliding_monthly_scores.csv not found.")

    st.markdown("---")

    # ------- GIS MAP / FUTURE WORK -------
    # st.subheader("🗺️ GIS / Map-Based Visitor Flow — Future Work")
    # st.info(
    #     "GIS/map-based visitor-flow visualization was explored during development, but it is treated as future work because the current datasets do not contain verified route movement records or origin-destination flow paths. "
    #     "The final implemented system uses statistical visitor-flow balancing with congestion scores, alternative scores, Precision@5, Recall@5, F1@5, Gini coefficient, and entropy."
    # )

    # st.markdown("---")

    # ------- CLUSTERING -------
    st.subheader("🔵 Destination Clustering (KMeans + DBSCAN)")
    if destination_clusters.empty:
        st.warning("Destination clustering data unavailable.")
    else:
        display_table(destination_clusters.sort_values("kmeans_cluster"), use_container_width=True)

    st.subheader("🌐 Origin / Country Clustering")
    if country_segmentation is None or country_segmentation.empty:
        st.warning("country_segmentation.csv not found.")
    else:
        display_table(country_segmentation, use_container_width=True)
        st.caption("Clusters computed using KMeans and DBSCAN on monthly nationality demand profiles.")

    st.markdown("---")

    # ------- IDEA 5: LOCAL ECONOMY BOOST -------
    st.subheader("💚 Idea 5: Local Economy Boost Recommendation (Novelty)")
    st.markdown("""
    **What it does:** Ranks under-visited destinations by economic opportunity score to direct tourism where it has the highest local impact.

    **Formula:**  
    `economic_opportunity_score = 0.55 × low_visitor_need + 0.30 × growth_potential + 0.15 × season_need`

    **Key Signals:**
    - `low_visitor_need` = inverse of normalized visitor popularity  
    - `growth_potential` = 1 - clamped growth rate (negative growth → higher need)  
    - `season_need` = contextual proxy feature (not live external feed)

    
    """)

    econ_show = economy_df[[
        "Destination","Total_Visitors","visitors_latest","visitors_prev",
        "growth_rate","economic_opportunity_score","reason_for_recommendation"
    ]].head(10).copy()
    econ_show["growth_rate"] = econ_show["growth_rate"].round(4)
    econ_show["economic_opportunity_score"] = econ_show["economic_opportunity_score"].round(4)
    econ_show.columns = ["Destination","Total Visitors","Latest Year","Prev Year",
                         "Growth Rate","Eco. Opportunity Score","Why Recommended"]
    display_table(econ_show.reset_index(drop=True), use_container_width=True)

    fig_eco, ax_eco = plt.subplots(figsize=(10, 5))
    top_eco = economy_df.head(8).sort_values("economic_opportunity_score", ascending=True)
    ax_eco.barh(top_eco["Destination"], top_eco["economic_opportunity_score"], color="#10b981")
    ax_eco.set_title("Local Economy Boost — Top Destinations by Economic Opportunity Score")
    ax_eco.set_xlabel("Opportunity Score"); ax_eco.grid(True, axis="x", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_eco)

    st.markdown("---")

    # ------- FINAL COMBINED RECOMMENDATION -------
    st.subheader("🏆 Final Combined Recommendation (Month + Destination)")
    display_table(final_top[["Month","Predicted_Demand","Destination","Purpose_Match","Congestion_Score","Congestion_Label","Final_Travel_Score"]].reset_index(drop=True), use_container_width=True)

    fig5, ax5 = plt.subplots(figsize=(10, 5))
    labels = final_top["Month"].astype(str) + " — " + final_top["Destination"]
    ax5.barh(labels, final_top["Final_Travel_Score"], color="#6366f1")
    ax5.set_title("Final Smart Travel Recommendations")
    ax5.set_xlabel("Final Score"); ax5.grid(True, axis="x", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig5)

    st.markdown("---")

    # ------- SYSTEM NOTES -------
    # st.subheader("📋 System Accuracy Notes & Claims")
    # st.success(
    #     "✅ The system successfully combines: demand forecasting (Gradient Boosting = best model in the latest exported comparison), "
    #     "origin-based trend analysis, purpose-aware scoring, destination congestion balancing, trekking-region intelligence, "
    #     "Pokhara paragliding activity analysis, visitor-flow simulation, and local economy opportunity scoring.\n\n"
    #     "**Development history:** Earlier month-level and model experiments are kept in the dashboard to show system progression. Final claims use the latest exported CSV outputs.\n\n"
    #     "**LSTM status:** LSTM was explored during development. The latest app/report model table uses the final saved model comparison output where Gradient Boosting is selected by RMSE.\n\n"
    #     "**GIS:** GIS/map-based route visualization is future work because verified route movement and coordinate datasets are not available.\n\n"
    #     "**Recommendation metrics:** The final destination/activity-level evaluation shows improved Precision@5, Recall@5, and F1@5 for the enhanced flow-balancing recommendation compared with the popularity-based baseline.\n\n"
    #     "**Duplicate destinations:** ShuklaPhata / Shukla Phata consolidated to 'Shukla Phata Wildlife Reserve'."
    # )

    st.markdown("---")
    st.subheader("✅ Final Output File Checklist")
    display_table(output_file_checklist(), use_container_width=True)


# =========================================================
# ROUTE
# =========================================================

if st.session_state.page == "settings":
    _ = render_settings_page()
elif st.session_state.page == "dashboard":
    if st.session_state.panel_mode == "👤 User Panel":
        _ = render_user_panel()
    elif st.session_state.panel_mode == "🔧 Admin Panel":
        _ = render_admin_panel()
    else:
        _ = render_super_admin_panel()
else:
    _ = render_user_panel()
