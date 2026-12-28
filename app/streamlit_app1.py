from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import html
import requests
import zipfile


try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
RESULTS = BASE / "results"

IMAGE_ARCHIVE_URL = (
    "https://github.com/MRai6/image-text-dataset-cleaner/releases/download/"
    "v1.0.0/deployment_images.zip"
)

@st.cache_resource(show_spinner="Loading dataset images...")
def prepare_deployment_images():
    image_dir = BASE / "deployment_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    if len(list(image_dir.glob("*.jpg"))) >= 1000:
        return image_dir

    archive_path = BASE / "deployment_images.zip"

    with requests.get(
        IMAGE_ARCHIVE_URL,
        stream=True,
        timeout=(20, 300)
    ) as response:
        response.raise_for_status()

        with open(archive_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(image_dir)

    archive_path.unlink(missing_ok=True)

    return image_dir
MODEL_NAME = "openai/clip-vit-base-patch32"
SWAP_THRESHOLD = 0.203557

st.set_page_config(page_title="CROSSCLEAN AI", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--bg:#070a10;--card:#0f1622;--hover:#162032;--line:rgba(56,189,248,.14);--text:#e7eef8;--muted:#8fa1b7;--cyan:#38bdf8;--teal:#2dd4bf;--green:#34d399;--amber:#fbbf24;--rose:#fb7185}
html,body,[class*="css"]{font-family:Inter,sans-serif}
.stApp{background:radial-gradient(ellipse at 8% -8%,rgba(56,189,248,.13),transparent 32%),radial-gradient(ellipse at 88% 0%,rgba(45,212,191,.10),transparent 28%),var(--bg);color:var(--text)}
[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none!important}
[data-testid="stHeader"]{background:rgba(7,10,16,.9);height:0;visibility:hidden}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stToolbar"],[data-testid="stDeployButton"]{display:none!important}
.block-container{max-width:1540px;padding:1.15rem 2.1rem 2.2rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.04em;color:#f3f7fc}
h1{font-size:2.2rem!important;font-weight:700}
.brand{font-family:'Space Grotesk',sans-serif;font-size:1.22rem;font-weight:700;letter-spacing:.1em;color:#f8fbff;margin:0;white-space:nowrap}
.brand span{color:var(--cyan);text-shadow:0 0 18px rgba(56,189,248,.65)}
.brand-sub,.eyebrow,.domain-label{font-family:'JetBrains Mono',monospace;text-transform:uppercase;letter-spacing:.14em}
.brand-sub{color:#7890a8;font-size:.58rem;margin-top:.15rem}
.eyebrow{font-size:.68rem;color:var(--teal)}
.domain-label{font-size:.62rem;color:#7790a8;margin:.35rem 0 .4rem}
.muted{color:var(--muted)}
.top-shell{border-bottom:1px solid rgba(148,163,184,.12);padding:.15rem 0 .9rem;margin-bottom:1rem}
.top-meta{display:flex;justify-content:flex-end;align-items:center;gap:.45rem;flex-wrap:wrap;padding-top:.15rem}
.top-pill{display:inline-flex;padding:.34rem .68rem;border-radius:999px;border:1px solid var(--line);background:rgba(15,22,34,.88);font-size:.67rem;font-weight:700;color:#b9cadb;white-space:nowrap}
.top-pill.model{color:#7dd3fc;background:rgba(56,189,248,.08)}
.top-pill.dataset{color:#5eead4;background:rgba(45,212,191,.08)}
div[data-testid="stSegmentedControl"]{background:rgba(15,22,34,.8);border:1px solid rgba(56,189,248,.13);border-radius:13px;padding:4px}
div[data-testid="stSegmentedControl"] button{border-radius:9px!important;color:#9fb1c5!important;font-weight:600!important}
div[data-testid="stSegmentedControl"] button[aria-pressed="true"]{background:linear-gradient(110deg,rgba(14,116,144,.42),rgba(13,148,136,.32))!important;color:#effaff!important;box-shadow:inset 0 0 0 1px rgba(56,189,248,.25)}
div[role="radiogroup"]{gap:.4rem}
div[role="radiogroup"] label{background:rgba(15,22,34,.8);border:1px solid var(--line);border-radius:999px;padding:.35rem .8rem}
.panel{background:linear-gradient(145deg,rgba(17,27,42,.97),rgba(12,19,30,.97));border:1px solid var(--line);border-radius:17px;padding:1rem 1.2rem;margin-bottom:.8rem;box-shadow:0 14px 38px rgba(0,0,0,.16)}
.hero-mesh{position:relative;overflow:hidden;border:1px solid rgba(56,189,248,.22);border-radius:22px;padding:1.6rem 1.7rem;margin:.35rem 0 1.25rem;background:radial-gradient(ellipse at 82% 10%,rgba(45,212,191,.19),transparent 32%),radial-gradient(ellipse at 10% 100%,rgba(56,189,248,.18),transparent 42%),linear-gradient(125deg,#101d2c,#0b1420 60%,#0b1d23);box-shadow:0 22px 60px rgba(0,0,0,.22)}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:2rem;font-weight:700;letter-spacing:-.05em;color:#f8fbff;margin:.35rem 0}
.hero-sub{font-size:.88rem;color:#a7b8cb;max-width:800px}.chip-row{display:flex;gap:.4rem;flex-wrap:wrap}.pipeline-chip{display:inline-block;margin:.8rem .35rem 0 0;padding:.32rem .65rem;border:1px solid rgba(45,212,191,.22);background:rgba(45,212,191,.07);color:#8deadd;border-radius:999px;font-size:.65rem;font-weight:700}
.hero-chip{display:inline-block;margin:.8rem .35rem 0 0;padding:.32rem .65rem;border:1px solid rgba(45,212,191,.22);background:rgba(45,212,191,.07);color:#8deadd;border-radius:999px;font-size:.65rem;font-weight:700}
.pipeline{display:flex;align-items:center;gap:.45rem;flex-wrap:wrap;margin:.8rem 0 1.15rem}
.pipeline-node{display:flex;align-items:center;gap:.4rem;padding:.55rem .72rem;background:#0f1927;border:1px solid rgba(56,189,248,.16);border-radius:11px;color:#c6d7e8;font-size:.72rem;font-weight:650}
.pipeline-node b{font-family:'JetBrains Mono',monospace;color:var(--teal);font-size:.65rem}
.pipeline-link{height:1px;width:22px;background:linear-gradient(90deg,var(--cyan),var(--teal));opacity:.65}
.kpi{position:relative;overflow:hidden;min-height:118px;padding:1rem 1.05rem;border-radius:16px;border:1px solid var(--line);background:linear-gradient(145deg,#142033,#0e1725);box-shadow:0 12px 28px rgba(0,0,0,.16);margin-bottom:.8rem}
.kpi:before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:linear-gradient(90deg,var(--cyan),var(--teal),transparent)}
.kpi-label{font-size:.66rem;text-transform:uppercase;letter-spacing:.1em;color:#94a9bf}
.kpi-value{font-family:'JetBrains Mono',monospace;font-size:1.6rem;font-weight:600;color:#f7fbff;margin:.34rem 0}
.kpi-note{font-size:.7rem;color:#8095ab}
.status-pill{display:inline-flex;padding:.32rem .7rem;border-radius:999px;border:1px solid;font-size:.68rem;font-weight:800;letter-spacing:.06em}
.status-pill.keep{color:var(--green);border-color:rgba(52,211,153,.35);background:rgba(52,211,153,.1)}
.status-pill.repair{color:var(--amber);border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.1)}
.status-pill.discard{color:var(--rose);border-color:rgba(251,113,133,.35);background:rgba(251,113,133,.1)}
.decision-callout{padding:.85rem 1rem;border-radius:12px;background:rgba(15,22,34,.86);border:1px solid var(--line);border-left:3px solid var(--cyan);margin:.55rem 0}
.gauge-wrap{background:#0b1320;border:1px solid rgba(56,189,248,.12);border-radius:13px;padding:.8rem .9rem;margin:.5rem 0 1rem}
.gauge-head{display:flex;justify-content:space-between;align-items:center;font-size:.75rem;color:#c8d7e6;margin-bottom:.6rem}
.gauge-value{font-family:'JetBrains Mono',monospace;font-weight:700;color:#f8fbff}
.gauge-track{height:12px;position:relative;border-radius:99px;background:linear-gradient(90deg,#fb7185 0%,#fbbf24 28%,#2dd4bf 56%,#38bdf8 100%);box-shadow:inset 0 0 0 1px rgba(255,255,255,.08)}
.gauge-marker{position:absolute;top:-5px;width:3px;height:22px;background:#fff;border:1px solid #0b1320;border-radius:3px;box-shadow:0 0 9px rgba(255,255,255,.75)}
.gauge-threshold{position:absolute;top:-5px;width:2px;height:22px;background:#fb7185;box-shadow:0 0 8px rgba(251,113,133,.85)}
.gauge-legend{display:flex;justify-content:space-between;gap:.5rem;flex-wrap:wrap;color:#8398ae;font-size:.62rem;margin-top:.65rem}
.step{border-left:2px solid var(--teal);padding:.1rem 0 .8rem .85rem;margin:.2rem 0}
.diff-removed{color:#fda4af;background:rgba(251,113,133,.13);text-decoration:line-through;padding:2px 4px;border-radius:4px}
.diff-added{color:#6ee7b7;background:rgba(52,211,153,.13);padding:2px 4px;border-radius:4px}
.object-supported{color:#6ee7b7;background:rgba(52,211,153,.16);border:1px solid rgba(52,211,153,.35);padding:2px 5px;border-radius:5px;font-weight:600}.object-unsupported{color:#fcd34d;background:rgba(251,191,36,.13);border:1px solid rgba(251,191,36,.35);padding:2px 5px;border-radius:5px;font-weight:600}
div[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);padding:13px 15px;border-radius:13px}
div[data-testid="stMetricValue"]{font-family:'JetBrains Mono',monospace;color:#f8fbff}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid rgba(56,189,248,.3);background:linear-gradient(105deg,#0e7490,#0f766e);color:#fff;font-weight:700;min-height:2.65rem}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#5eead4;color:#fff}
div[data-testid="stTextArea"] textarea,div[data-testid="stTextInput"] input,div[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:#0d1725;border-color:rgba(148,163,184,.17);border-radius:10px}
div[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:rgba(15,22,34,.7)}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
.empty-state{padding:1.5rem;border:1px dashed rgba(56,189,248,.22);border-radius:14px;background:rgba(15,22,34,.5);color:#94a3b8;text-align:center}
[data-testid="stFileUploader"] section{background:#0d1725;border:1px dashed rgba(56,189,248,.24);border-radius:12px}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def read_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_data():
    return {
        "main": read_csv(DATA / "filtered_captions.csv"),
        "objects": read_csv(DATA / "coco_objects.csv"),
        "swap": read_csv(RESULTS / "swap_detection_results.csv"),
        "text": read_csv(RESULTS / "text_anomaly_results.csv"),
        "repair": read_csv(RESULTS / "caption_repair_results.csv"),
        "repair_summary": read_csv(RESULTS / "caption_repair_summary.csv"),
    }

D = load_data()
df = D["main"]
if df.empty:
    st.error(f"Required dataset missing or empty: {DATA / 'filtered_captions.csv'}")
    st.stop()

@st.cache_resource(show_spinner="Loading CLIP ViT-B/32 on CPU…")
def load_clip_model():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)
    model.eval()
    return processor, model

def header(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="muted">{subtitle}</p>', unsafe_allow_html=True)

def kpi_card(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-note">{html.escape(str(note))}</div></div>',
        unsafe_allow_html=True,
    )

def decision_badge(decision):
    key = str(decision).strip().lower()
    css_class = key if key in {"keep", "repair", "discard"} else ""
    st.markdown(
        f'<span class="status-pill {css_class}">{html.escape(str(decision).upper())}</span>',
        unsafe_allow_html=True,
    )

def render_confusion_matrix(values, row_labels, col_labels, title=None):
    vals = np.asarray(values, dtype=int)
    total = max(int(vals.sum()), 1)
    percentages = vals / total * 100
    if title:
        st.markdown(f"**{html.escape(title)}**")
    if PLOTLY_AVAILABLE:
        annotations = []
        for i, row_label in enumerate(row_labels):
            for j, col_label in enumerate(col_labels):
                annotations.append(dict(
                    x=col_label, y=row_label,
                    text=f"<b>{vals[i, j]:,}</b><br><span style='font-size:10px'>{percentages[i, j]:.1f}%</span>",
                    showarrow=False, font=dict(color="#f3f8ff", size=14),
                ))
        fig = go.Figure(data=go.Heatmap(
            z=vals, x=list(col_labels), y=list(row_labels),
            colorscale=[[0, "#101b2b"], [.45, "#155e75"], [1, "#2dd4bf"]],
            showscale=False, customdata=percentages,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<br>Share: %{customdata:.1f}%<extra></extra>",
        ))
        fig.update_layout(annotations=annotations, height=270, margin=dict(l=8,r=8,t=12,b=8),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="Inter",color="#cbd5e1"))
        fig.update_xaxes(side="bottom",showgrid=False,zeroline=False)
        fig.update_yaxes(autorange="reversed",showgrid=False,zeroline=False)
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    else:
        st.warning("Install Plotly to view the interactive confusion matrix.")
        st.dataframe(pd.DataFrame(vals,index=row_labels,columns=col_labels),use_container_width=True)

def plotly_layout(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1"),
        margin=dict(l=12, r=12, t=28, b=12),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.08)"),
    )
    return fig

def similarity_gauge(score, label="CLIP cosine similarity"):
    if score is None or pd.isna(score):
        st.markdown('<div class="empty-state">No CLIP score is available for this record.</div>', unsafe_allow_html=True)
        return
    value = float(score)
    pos = min(100.0, max(0.0, value * 100))
    threshold_pos = SWAP_THRESHOLD * 100
    st.markdown(
        f'<div class="gauge-wrap"><div class="gauge-head"><span>{html.escape(label)}</span>'
        f'<span class="gauge-value">{value:.4f}</span></div>'
        f'<div class="gauge-track"><span class="gauge-threshold" style="left:{threshold_pos:.3f}%"></span>'
        f'<span class="gauge-marker" style="left:calc({pos:.3f}% - 1px)"></span></div>'
        f'<div class="gauge-legend"><span>0.00</span><span>Swap threshold {SWAP_THRESHOLD:.6f}</span>'
        f'<span>GMM means: D .1536 · R .2791 · K .3203</span><span>1.00</span></div>'
        '<div class="muted" style="font-size:.62rem;margin-top:.25rem">GMM component means are reference points, not calibrated decision boundaries.</div></div>',
        unsafe_allow_html=True,
    )

def mean_col(frame, col):
    if col not in frame:
        return None
    s = pd.to_numeric(frame[col], errors="coerce").dropna()
    return float(s.mean()) if len(s) else None

def fmt(x):
    return "—" if x is None or pd.isna(x) else f"{x:.4f}"

def image_path(row):
    raw = row.get("image_path", "")

    if pd.isna(raw):
        return None

    # First, check the original path (works locally).
    p = Path(str(raw))
    if p.exists():
        return p

    # On Streamlit Cloud, use the downloaded deployment images.
    deployment_dir = prepare_deployment_images()
    filename = p.name
    fallback_path = deployment_dir / filename

    return fallback_path if fallback_path.exists() else None

def render_object_evidence_caption(caption, mention_details, supported_names):
    """Render caption text with annotation-supported / unsupported spans highlighted."""
    caption = str(caption or "")
    spans = []
    for item in mention_details or []:
        try:
            start = int(item.get("start", -1))
            end = int(item.get("end", -1))
            if 0 <= start < end <= len(caption):
                spans.append((start, end, str(item.get("object_name", "")), str(item.get("matched_text", caption[start:end]))))
        except (TypeError, ValueError):
            continue

    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    parts = []
    cursor = 0
    for start, end, object_name, matched_text in spans:
        if start < cursor:
            continue
        parts.append(html.escape(caption[cursor:start]))
        # The object name is supported only when the caller marks it in the detail record.
        css_class = "object-supported" if object_name in supported_names else "object-unsupported"
        label = "annotation-supported" if css_class == "object-supported" else "potentially-unsupported"
        parts.append(
            f'<span class="{css_class}" title="{label}: {html.escape(object_name)}">'
            f'{html.escape(caption[start:end])}</span>'
        )
        cursor = end
    parts.append(html.escape(caption[cursor:]))
    return "".join(parts)


def explain(row):
    original = str(row.get("original_caption", "")).strip()
    noisy = str(row.get("noisy_caption", "")).strip()
    score = pd.to_numeric(row.get("noisy_clip_score"), errors="coerce")
    gmm = str(row.get("filter_decision", "UNKNOWN")).upper()
    if original == noisy:
        return "KEEP", "Original and noisy captions are identical. This is an oracle-assisted override."
    if pd.notna(score) and score <= SWAP_THRESHOLD:
        return "DISCARD", f"Potential swap: CLIP score {score:.4f} ≤ threshold {SWAP_THRESHOLD:.6f}."
    t = D["text"]
    if not t.empty and "caption_id" in t and "detected_anomalies" in t:
        match = t[t.caption_id == row.get("caption_id")]
        if not match.empty and pd.notna(match.iloc[0]["detected_anomalies"]):
            a = str(match.iloc[0]["detected_anomalies"])
            if a.strip() not in ("", "[]", "None"):
                return "REPAIR", f"Rule-based text anomaly: {a}"
    if gmm == "DISCARD":
        return "DISCARD", "GMM classified the caption as DISCARD."
    if gmm == "REPAIR":
        return "REPAIR", "GMM classified the caption as REPAIR."
    return "KEEP", "No higher-priority rule fired; GMM decision is KEEP."

# Simplified navigation: one main destination per workspace; secondary tools open on demand.
def _go_to(domain_name, page_name):
    st.session_state["active_workspace_domain"] = domain_name
    st.session_state["active_workspace_page"] = page_name

main_domains = ["Interactive Labs", "Evaluation & Benchmarks"]
active_domain = st.session_state.get("active_workspace_domain", "Interactive Labs")
active_page = st.session_state.get("active_workspace_page", "Caption Comparison Lab")

st.markdown('<div class="top-shell">', unsafe_allow_html=True)
brand_col, nav_col, status_col = st.columns([1.05, 2.8, 1.55], vertical_alignment="center")
with brand_col:
    st.markdown('<div class="brand">CROSSCLEAN<span> AI</span></div><div class="brand-sub">IMAGE–TEXT QUALITY SYSTEM</div>', unsafe_allow_html=True)
with nav_col:
    st.markdown('<div class="domain-label">WORKSPACE</div>', unsafe_allow_html=True)
    n1, n2, n3 = st.columns([1, 1.25, .7])
    with n1:
        if st.button("Interactive Labs", use_container_width=True, type="primary" if active_domain == "Interactive Labs" else "secondary"):
            _go_to("Interactive Labs", "Caption Comparison Lab")
            st.rerun()
    with n2:
        if st.button("Evaluation & Benchmarks", use_container_width=True, type="primary" if active_domain == "Evaluation & Benchmarks" else "secondary"):
            _go_to("Evaluation & Benchmarks", "Upload & Evaluate")
            st.rerun()
    with n3:
        if st.button("Overview", use_container_width=True, type="secondary"):
            _go_to("Overview & Analytics", "Overview")
            st.rerun()
with status_col:
    st.markdown('<div class="top-meta"><span class="top-pill model">● CLIP ViT-B/32 · CPU</span><span class="top-pill dataset">● COCO 2017</span></div>', unsafe_allow_html=True)

active_domain = st.session_state.get("active_workspace_domain", "Interactive Labs")
page = st.session_state.get("active_workspace_page", "Caption Comparison Lab")
if active_domain == "Interactive Labs":
    page = page if page in ["Caption Comparison Lab", "Decision Simulator", "Caption Repair Playground", "Object Verification Lab"] else "Caption Comparison Lab"
    domain = "Interactive Labs"
elif active_domain == "Evaluation & Benchmarks":
    page = page if page in ["Upload & Evaluate", "Model Performance", "Experiment Playground"] else "Upload & Evaluate"
    domain = "Evaluation & Benchmarks"
else:
    page = page if page in ["Overview", "Dataset Investigation"] else "Overview"
    domain = "Overview & Analytics"
st.session_state["active_workspace_page"] = page
st.markdown('</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="top-meta" style="justify-content:space-between;margin:.1rem 0 1.15rem">'
    f'<span class="muted" style="font-size:.72rem">{html.escape(domain)} <span style="color:#38bdf8">/</span> {html.escape(page)}</span>'
    '<span class="muted" style="font-size:.68rem">LOCAL INFERENCE · NO PAID API CALLS</span></div>',
    unsafe_allow_html=True,
)

if page == "Overview":
    if st.button("Open Dataset Investigation", use_container_width=False):
        _go_to("Overview & Analytics", "Dataset Investigation")
        st.rerun()
    header("01 / SYSTEM OVERVIEW", "Cleaning noisy image–text pairs",
           "A modular pipeline for detecting suspicious captions, assigning cleaning actions, and inspecting the evidence behind each decision.")
    n = len(df)
    nimg = df.image_id.nunique() if "image_id" in df else 0
    clean = int((df.is_corrupted == 0).sum()) if "is_corrupted" in df else 3502
    corrupt = int((df.is_corrupted == 1).sum()) if "is_corrupted" in df else 1500
    st.markdown(
        '<div class="hero-mesh"><div class="eyebrow">CROSSCLEAN / QUALITY PIPELINE</div>'
        '<div class="hero-title">Dataset quality control, from signal to decision.</div>'
        '<div class="hero-sub">A reproducible research workflow combining CLIP alignment, statistical filtering, rule-based anomaly checks and reference-assisted verification.</div>'
        '<div class="chip-row"><span class="pipeline-chip">● DATA LOADED</span>'
        '<span class="pipeline-chip">● CLIP SCORES READY</span>'
        '<span class="pipeline-chip">● FILTERING EVALUATED</span>'
        '<span class="pipeline-chip">● INTERACTIVE LABS ONLINE</span></div></div>',
        unsafe_allow_html=True,
    )
    c = st.columns(4)
    for col, label, value, note in zip(
        c,
        ["Caption pairs", "Unique images", "Clean pairs", "Corrupted pairs"],
        [f"{n:,}", f"{nimg:,}", f"{clean:,}", f"{corrupt:,}"],
        ["COCO experimental subset", "Selected image records", "70.0% of pairs", "30.0% synthetic corruptions"],
    ):
        with col:
            kpi_card(label, value, note)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### Pipeline")
        st.markdown(
            '<div class="pipeline">'
            '<div class="pipeline-node"><b>01</b> Dataset prep</div><span class="pipeline-link"></span>'
            '<div class="pipeline-node"><b>02</b> CLIP scoring</div><span class="pipeline-link"></span>'
            '<div class="pipeline-node"><b>03</b> GMM filter</div><span class="pipeline-link"></span>'
            '<div class="pipeline-node"><b>04</b> Anomaly checks</div><span class="pipeline-link"></span>'
            '<div class="pipeline-node"><b>05</b> Decision & repair</div></div>',
            unsafe_allow_html=True,
        )
        st.caption("Image IDs are split before synthetic corruption. CLIP, GMM, rule-based anomaly checks and reference-assisted repair contribute separate evidence.")
    with right:
        st.markdown("### Dataset composition")
        if "corruption_type" in df:
            composition = df["corruption_type"].fillna("unknown").value_counts().rename_axis("Corruption type").reset_index(name="Pairs")
            if PLOTLY_AVAILABLE:
                palette = {"clean": "#38bdf8", "swap": "#fb7185", "junk_insertion": "#fbbf24", "truncation": "#2dd4bf"}
                fig = px.bar(composition, x="Pairs", y="Corruption type", orientation="h", color="Corruption type",
                             color_discrete_map=palette, text="Pairs", hover_data={"Pairs": ":,"})
                fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
                st.plotly_chart(plotly_layout(fig, 280), use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Install Plotly to enable the interactive dataset composition chart.")
                st.dataframe(composition, use_container_width=True, hide_index=True)
        st.markdown("### Mean CLIP similarity")
        x, y = st.columns(2)
        x.metric("Original", fmt(mean_col(df, "original_clip_score")))
        y.metric("Noisy", fmt(mean_col(df, "noisy_clip_score")))
        st.caption("Similarity is an alignment signal, not a probability of correctness.")
    st.divider()
    st.markdown("### Key findings")
    a, b, c = st.columns(3)
    a.metric("Swap detection F1", "95.28%")
    b.metric("Text anomaly F1", "93.09%")
    c.metric("GMM test ROC-AUC", "83.02%")
    st.info("These results come from a controlled synthetic-corruption experiment. They do not establish general performance on arbitrary web-scale captions.")

elif page == "Caption Comparison Lab":
    header("01 / IMAGE–TEXT WORKBENCH", "Caption Comparison Lab",
           "Upload one image, enter candidate captions, and compare their CLIP alignment.")
    st.markdown("**More tools** · Open a tool only when you need it.")
    tool_cols = st.columns(3)
    for col, label, target in zip(tool_cols, ["Decision Simulator", "Caption Repair", "Object Verification"], ["Decision Simulator", "Caption Repair Playground", "Object Verification Lab"]):
        with col:
            if st.button(label, use_container_width=True):
                _go_to("Interactive Labs", target)
                st.rerun()
    st.caption("• Compare candidate captions  • Simulate KEEP / REPAIR / DISCARD  • Inspect repair and object evidence")
    left, right = st.columns([1, 1.15])
    with left:
        uploaded_lab = st.file_uploader("Upload an image for comparison", type=["png", "jpg", "jpeg", "webp"], key="lab_image")
        lab_image = None
        if uploaded_lab:
            try:
                lab_image = Image.open(uploaded_lab).convert("RGB")
                st.image(lab_image, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not open image: {exc}")
    with right:
        candidate_text = st.text_area(
            "Candidate captions — one per line",
            value="A world map showing continents and oceans.\nA hotdog with a cat beside it.\nA satellite image of the Earth.\nA physical map showing mountains and terrain.",
            height=190,
            help="Enter 2–10 candidate captions. Each line is evaluated independently."
        )
        candidates = [line.strip() for line in candidate_text.splitlines() if line.strip()]
        run_lab = st.button("Compare candidate captions", type="primary", use_container_width=True, disabled=(lab_image is None or len(candidates) < 2))
        if len(candidates) > 10:
            st.warning("Please use no more than 10 candidate captions.")
    if run_lab and lab_image is not None:
        if len(candidates) > 10:
            st.error("Reduce the list to 10 captions or fewer.")
        else:
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
                from torch.nn.functional import normalize

                proc, mdl = load_clip_model()
                with st.spinner(f"Comparing {len(candidates)} captions…"):
                    inputs = proc(images=lab_image, text=candidates, padding=True, truncation=True, max_length=77, return_tensors="pt")
                    with torch.inference_mode():
                        image_out = mdl.get_image_features(pixel_values=inputs["pixel_values"])
                        text_out = mdl.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
                        image_vec = normalize(image_out.pooler_output, dim=-1)
                        text_vec = normalize(text_out.pooler_output, dim=-1)
                        scores = (image_vec @ text_vec.T).squeeze(0).cpu().numpy()
                results = pd.DataFrame({"Rank": range(1, len(candidates)+1), "Caption": candidates, "Cosine similarity": scores})
                results = results.sort_values("Cosine similarity", ascending=False).reset_index(drop=True)
                results["Rank"] = range(1, len(results)+1)
                st.session_state["caption_lab_results"] = results
                st.session_state["caption_lab_image"] = lab_image
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
    if "caption_lab_results" in st.session_state:
        results = st.session_state["caption_lab_results"]
        st.divider()
        st.markdown("### Ranking")
        best = results.iloc[0]
        a, b = st.columns([1, 2])
        a.metric("Highest similarity", f"{best['Cosine similarity']:.4f}", "Rank 1")
        similarity_gauge(float(best["Cosine similarity"]), "Top-ranked candidate")
        with b:
            st.markdown("**Top-ranked caption**")
            st.write(best["Caption"])
            st.caption("This is the strongest relative match among the candidates entered—not a guarantee of factual correctness.")
        if PLOTLY_AVAILABLE:
            fig = px.bar(results, x="Cosine similarity", y="Caption", orientation="h",
                         color="Cosine similarity", color_continuous_scale=["#fb7185", "#fbbf24", "#2dd4bf", "#38bdf8"],
                         hover_data={"Rank": True, "Cosine similarity": ":.4f", "Caption": True})
            fig.add_vline(x=SWAP_THRESHOLD, line_dash="dash", line_color="#fb7185",
                          annotation_text=f"Swap threshold {SWAP_THRESHOLD:.3f}")
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(plotly_layout(fig, max(300, 52 * len(results))), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Install Plotly to enable the interactive caption ranking chart.")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button("Download comparison as CSV", results.to_csv(index=False).encode("utf-8"), "caption_comparison.csv", "text/csv")
        st.info("Scores are comparable within this candidate set. CLIP similarity is not a calibrated probability, and small score differences should not be over-interpreted.")

elif page == "Decision Simulator":
    header("04 / INTERACTIVE WORKBENCH", "Decision Simulator",
           "Change the evidence and watch the combined decision update immediately. This is a hypothetical simulation; it does not alter your dataset.")
    st.markdown("### Configure a hypothetical caption pair")
    c1, c2 = st.columns(2)
    with c1:
        original_sim = st.text_area("Original caption (reference)", "A dog running across a grassy field.", height=90, key="sim_original")
        noisy_sim = st.text_area("Noisy caption", "A dog running across a grassy field.", height=90, key="sim_noisy")
    with c2:
        clip_sim = st.slider("Noisy CLIP similarity score", min_value=0.0, max_value=1.0, value=0.28, step=0.001, help="Explore how the CLIP score affects the simulated decision.", key="sim_clip_score")
        gmm_sim = st.selectbox("GMM decision", ["KEEP", "REPAIR", "DISCARD"], index=0, key="sim_gmm")
        junk_sim = st.checkbox("Known junk / metadata anomaly detected", value=False, key="sim_junk")
        trunc_sim = st.checkbox("Possible truncation detected", value=False, key="sim_trunc")

    threshold_sim = st.slider(
        "Swap detection threshold", min_value=0.05, max_value=0.50,
        value=float(SWAP_THRESHOLD), step=0.001, format="%.3f",
        help=f"The experiment's selected threshold is {SWAP_THRESHOLD:.6f}. Change it here for a hypothetical simulation.",
        key="sim_threshold",
    )
    st.caption(f"Project's fixed experimental threshold: {SWAP_THRESHOLD:.6f} · Your current simulation threshold: {threshold_sim:.3f}")
    similarity_gauge(clip_sim, "Simulated noisy-caption similarity")

    # Live evaluation: no submit button and no stale session-state result.
    # Equality is determined from the actual text fields, matching the project logic.
    identical_now = original_sim.strip() == noisy_sim.strip()
    anomaly_types = []
    if junk_sim:
        anomaly_types.append("promotional_text")
    if trunc_sim:
        anomaly_types.append("possible_truncation")

    if identical_now:
        sim_decision = "KEEP"
        sim_reason = "Original and noisy captions are identical. The oracle-assisted override fires first, so later rules are not evaluated."
        fired = "Identical-caption override"
        fired_order = 1
    elif clip_sim <= threshold_sim:
        sim_decision = "DISCARD"
        sim_reason = f"CLIP score {clip_sim:.3f} is at or below the current simulation threshold {threshold_sim:.3f}."
        fired = "Potential image-caption swap"
        fired_order = 2
    elif anomaly_types:
        sim_decision = "REPAIR"
        sim_reason = "Textual anomaly detected: " + ", ".join(anomaly_types)
        fired = "Text anomaly rule"
        fired_order = 3
    elif gmm_sim == "DISCARD":
        sim_decision = "DISCARD"
        sim_reason = "No higher-priority rule fired; the GMM decision is DISCARD."
        fired = "GMM discard"
        fired_order = 4
    elif gmm_sim == "REPAIR":
        sim_decision = "REPAIR"
        sim_reason = "No higher-priority rule fired; the GMM decision is REPAIR."
        fired = "GMM repair"
        fired_order = 4
    else:
        sim_decision = "KEEP"
        sim_reason = "No higher-priority rule fired; the GMM decision is KEEP."
        fired = "GMM keep / default"
        fired_order = 4

    st.divider()
    st.markdown("### Live simulation result")
    r1, r2, r3 = st.columns(3)
    r1.metric("Final action", sim_decision)
    r2.metric("Rule that fired", fired)
    r3.metric("Current CLIP threshold", f"≤ {threshold_sim:.3f}")
    st.markdown(f'<div class="panel"><b>Why this decision?</b><br>{sim_reason}</div>', unsafe_allow_html=True)

    if identical_now:
        st.info("The captions currently match exactly after trimming leading/trailing whitespace. Edit either caption to test the CLIP, anomaly, and GMM rules.")
    else:
        st.caption(f"Caption equality check: not identical · CLIP score: {clip_sim:.3f} · Threshold: {threshold_sim:.3f} · GMM input: {gmm_sim}")

    st.markdown("### Decision priority")
    priority = [
        ("1", "Identical-caption override", "KEEP", "Checked first; requires the original reference."),
        ("2", "CLIP swap threshold", "DISCARD", f"Fires when score ≤ {threshold_sim:.3f}."),
        ("3", "Text anomaly", "REPAIR", "Fires when junk or possible truncation is flagged."),
        ("4", "GMM decision", gmm_sim, "Used only when none of the earlier rules fires."),
    ]
    for number, name, action, detail in priority:
        active = (number == str(fired_order))
        marker = "ACTIVE RULE → " if active else ""
        st.markdown(
            f'<div class="step"><span class="eyebrow">{number} · {action} {"· ACTIVE" if active else ""}</span><br><b>{marker}{name}</b><br><span class="muted">{detail}</span></div>',
            unsafe_allow_html=True,
        )
    st.warning("Simulation only. The adjustable threshold is used only here; it does not change the project's fixed SWAP_THRESHOLD, retrain the GMM, or modify stored results.")


elif page == "Caption Repair Playground":
    header(
        "05 / INTERACTIVE WORKBENCH",
        "Caption Repair Playground",
        "Test the project's existing repair rules on a caption. Inspect exactly what was changed and which method was applied.",
    )

    st.markdown(
        '<div class="panel"><b>What this tool can repair</b><br>'
        '<span class="muted">It can remove phrases from the known junk-phrase list. If you provide the original reference and the noisy caption is a shorter prefix, it can restore the original caption. It does not invent missing visual details or repair image-caption swaps.</span></div>',
        unsafe_allow_html=True,
    )

    import sys
    import difflib
    import html as html_lib

    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))

    try:
        from src.caption_repair import repair_caption, is_prefix_truncation, remove_junk
        repair_module_ready = True
    except Exception as import_error:
        repair_module_ready = False
        st.error(f"Could not import the existing caption repair module: {import_error}")

    if repair_module_ready:
        left, right = st.columns(2)
        with left:
            noisy_input = st.text_area(
                "Noisy caption",
                value="A dog running across a grassy field best deals available today",
                height=150,
                key="repair_noisy_input",
                placeholder="Enter a caption that may contain junk text or truncation…",
            )
        with right:
            original_input = st.text_area(
                "Original caption reference (optional)",
                value="",
                height=150,
                key="repair_original_input",
                placeholder="Provide the original caption to enable reference-based truncation recovery…",
            )

        run_repair = st.button(
            "Repair caption",
            type="primary",
            disabled=not noisy_input.strip(),
            key="run_caption_repair",
        )

        if run_repair:
            reference_provided = bool(original_input.strip())
            reference_is_prefix = (
                is_prefix_truncation(noisy_input, original_input)
                if reference_provided else None
            )
            junk_cleaned = remove_junk(noisy_input)
            junk_was_found = junk_cleaned != noisy_input.strip()

            repair_result = repair_caption(
                noisy_input,
                original_input if reference_provided else None,
            )
            repaired = repair_result["repaired_caption"]
            method = repair_result["repair_method"]
            applied = bool(repair_result["repair_applied"])

            st.session_state["repair_playground_result"] = {
                "noisy": noisy_input,
                "original": original_input,
                "repaired": repaired,
                "method": method,
                "applied": applied,
                "reference_provided": reference_provided,
                "reference_is_prefix": reference_is_prefix,
                "junk_was_found": junk_was_found,
            }

        result = st.session_state.get("repair_playground_result")

        if result:
            st.divider()
            st.markdown("### Repair result")
            c1, c2, c3 = st.columns(3)
            c1.metric("Repair applied", "Yes" if result["applied"] else "No")
            c2.metric("Method", result["method"].replace("_", " ").title())
            c3.metric("Characters changed", abs(len(result["noisy"]) - len(result["repaired"])))

            if result["reference_provided"]:
                if result["reference_is_prefix"]:
                    st.success("Reference check passed: the noisy caption is a shorter prefix of the supplied original. Reference-based truncation recovery is applicable.")
                else:
                    st.warning("Reference check failed: the noisy caption is not a shorter prefix of the supplied original. The repair module will not replace it with that reference.")
            else:
                st.info("No original reference supplied. Reference-based truncation recovery is unavailable; only known junk-phrase removal can be attempted.")

            before, after = st.columns(2)
            with before:
                st.markdown("**Before**")
                st.markdown(
                    f'<div class="panel">{html_lib.escape(result["noisy"])}</div>',
                    unsafe_allow_html=True,
                )
            with after:
                st.markdown("**After**")
                st.markdown(
                    f'<div class="panel">{html_lib.escape(result["repaired"])}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("### Change inspection")
            before_tokens = result["noisy"].split()
            after_tokens = result["repaired"].split()
            matcher = difflib.SequenceMatcher(
                a=before_tokens,
                b=after_tokens,
                autojunk=False,
            )
            removed = []
            added = []
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag in ("delete", "replace"):
                    removed.extend(before_tokens[i1:i2])
                if tag in ("insert", "replace"):
                    added.extend(after_tokens[j1:j2])

            diff_parts = []
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    diff_parts.extend(html.escape(token) for token in before_tokens[i1:i2])
                elif tag in ("delete", "replace"):
                    diff_parts.extend(
                        f'<span class="diff-removed">{html.escape(token)}</span>'
                        for token in before_tokens[i1:i2]
                    )
                    if tag == "replace":
                        diff_parts.extend(
                            f'<span class="diff-added">{html.escape(token)}</span>'
                            for token in after_tokens[j1:j2]
                        )
                elif tag == "insert":
                    diff_parts.extend(
                        f'<span class="diff-added">{html.escape(token)}</span>'
                        for token in after_tokens[j1:j2]
                    )
            st.markdown("**Inline change map**")
            st.markdown(
                '<div class="panel" style="line-height:2.2">' + " ".join(diff_parts) + '</div>',
                unsafe_allow_html=True,
            )
            removed_col, added_col = st.columns(2)
            with removed_col:
                st.markdown("**Removed from noisy caption**")
                st.markdown(" ".join(f'<span class="diff-removed">{html.escape(t)}</span>' for t in removed) if removed else '<span class="muted">No words removed.</span>', unsafe_allow_html=True)
            with added_col:
                st.markdown("**Added or restored**")
                st.markdown(" ".join(f'<span class="diff-added">{html.escape(t)}</span>' for t in added) if added else '<span class="muted">No words added.</span>', unsafe_allow_html=True)

            if result["method"] == "reference_based_truncation_recovery":
                st.info(
                    "The noisy caption was identified as a shorter prefix of the supplied original reference. "
                    "The original reference was restored; this is reference-assisted recovery, not generated text."
                )
            elif result["method"] == "rule_based_junk_removal":
                st.success(
                    "The repair module removed one or more phrases from its predefined junk-phrase list."
                )
            elif result["method"] == "no_repair_needed":
                if result["reference_provided"] and not result["reference_is_prefix"]:
                    st.warning(
                        "Why no repair happened: no known junk phrase was found, and the supplied reference does not match the noisy caption's beginning. "
                        "The current repair algorithm cannot safely infer a replacement for an unrelated or semantically different caption, so it preserves the input."
                    )
                    st.caption(
                        "Important: this is a reference-compatibility check, not a semantic mismatch detector. The module does not determine which caption is visually correct."
                    )
                elif not result["reference_provided"] and not result["junk_was_found"]:
                    st.info(
                        "Why no repair happened: no known junk phrase was found, and no original reference was supplied for truncation recovery. The caption was preserved unchanged."
                    )
                else:
                    st.info(
                        "No supported repair rule matched this caption. The text was preserved unchanged."
                    )
            else:
                st.warning(f"Repair method reported by the module: {result['method']}")

            export = pd.DataFrame([{
                "noisy_caption": result["noisy"],
                "original_reference": result["original"],
                "repaired_caption": result["repaired"],
                "repair_applied": result["applied"],
                "repair_method": result["method"],
            }])
            st.download_button(
                "Download repair result as CSV",
                export.to_csv(index=False).encode("utf-8"),
                file_name="caption_repair_playground_result.csv",
                mime="text/csv",
            )

            st.caption(
                "This playground runs the existing src/caption_repair.py implementation. "
                "It does not modify the dataset or the saved experiment results."
            )


elif page == "Object Verification Lab":
    header(
        "06 / INTERACTIVE WORKBENCH",
        "Object Verification Lab",
        "Compare objects mentioned in a caption with the available COCO annotations for a selected image.",
    )
    st.markdown(
        '<div class="panel"><b>Interpretation</b><br><span class="muted">An object absent from the annotation list is only a potentially unsupported mention. COCO annotations cover 80 categories and may be incomplete; this is not proof of hallucination or a general-purpose visual detector.</span></div>',
        unsafe_allow_html=True,
    )

    try:
        import sys
        if str(BASE) not in sys.path:
            sys.path.insert(0, str(BASE))
        from src.object_verification import (
            load_object_annotations,
            verify_caption,
            detect_object_omissions,
        )
        object_module_ready = True
        object_module_error = None
    except Exception as exc:
        object_module_ready = False
        object_module_error = str(exc)

    if not object_module_ready:
        st.error(f"Could not load src/object_verification.py: {object_module_error}")
    else:
        objects_df = D["objects"]
        if objects_df.empty:
            st.warning("The COCO object annotation file is missing or empty.")
        else:
            available_ids = sorted(objects_df["image_id"].dropna().unique().tolist())
            object_image_id = st.selectbox(
                "Choose a dataset image ID",
                available_ids,
                format_func=lambda x: str(int(x)) if float(x).is_integer() else str(x),
                key="object_lab_image_id",
            )
            image_rows = df[df["image_id"] == object_image_id]
            if image_rows.empty:
                image_rows = df[df["image_id"].astype(str) == str(object_image_id)]

            image_row = image_rows.iloc[0] if not image_rows.empty else None
            if image_row is not None:
                img_path = image_path(image_row)
                if img_path:
                    st.image(str(img_path), caption=f"Image {object_image_id}", width=420)
                st.caption(f"Dataset image · {len(image_rows)} caption pair(s) available")

            default_caption = ""
            if image_row is not None:
                default_caption = str(image_row.get("noisy_caption", ""))
            verify_text = st.text_area(
                "Caption to verify",
                value=default_caption,
                height=110,
                key="object_lab_caption",
                placeholder="Enter a caption describing the selected image…",
            )
            original_for_omission = st.text_input(
                "Original caption (optional, for omission comparison)",
                value=str(image_row.get("original_caption", "")) if image_row is not None else "",
                key="object_lab_original",
            )

            if st.button("Verify object mentions", type="primary", disabled=not verify_text.strip(), key="run_object_verification"):
                try:
                    annotations = load_object_annotations()
                    verification = verify_caption(object_image_id, verify_text, annotations)
                    st.session_state["object_lab_result"] = {
                        "image_id": object_image_id,
                        "caption": verify_text,
                        "original": original_for_omission,
                        "verification": verification,
                    }
                except TypeError:
                    # Compatibility with versions where annotation data is loaded internally.
                    try:
                        verification = verify_caption(object_image_id, verify_text)
                        st.session_state["object_lab_result"] = {
                            "image_id": object_image_id,
                            "caption": verify_text,
                            "original": original_for_omission,
                            "verification": verification,
                        }
                    except Exception as exc:
                        st.error(f"Verification failed: {exc}")
                except Exception as exc:
                    st.error(f"Verification failed: {exc}")

            object_result = st.session_state.get("object_lab_result")
            if object_result and str(object_result["image_id"]) == str(object_image_id):
                result = object_result["verification"]
                st.divider()
                st.markdown("### Verification result")
                status = result.get("verification_status", "UNKNOWN")
                st.metric("Verification status", str(status).replace("_", " ").title())
                if result.get("annotation_available") is False:
                    st.warning("No COCO object annotations are available for this image. The tool cannot perform this reference comparison.")
                supported = result.get("supported_objects", []) or []
                unsupported = result.get("unsupported_objects", []) or []
                mentioned = result.get("mentioned_objects", []) or []
                annotated = result.get("annotated_objects", []) or []

                mention_details = result.get("mention_details", []) or []
                supported_mentions = result.get("supported_mentions", []) or []
                unsupported_mentions = result.get("unsupported_mentions", []) or []
                unsupported_rate = result.get("unsupported_mention_rate")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Object categories mentioned", len(mentioned))
                m2.metric("Supported categories", len(supported))
                m3.metric("Potentially unsupported", len(unsupported))
                m4.metric(
                    "Unsupported mention rate",
                    "N/A" if unsupported_rate is None else f"{float(unsupported_rate):.1%}",
                )

                if mention_details:
                    st.markdown("### Caption evidence")
                    supported_names = {str(item.get("object_name", "")) for item in supported_mentions}
                    # Support is category-level; all occurrences of a supported category share that evidence label.
                    supported_names = set(map(str, supported))
                    highlighted = render_object_evidence_caption(
                        object_result["caption"], mention_details, supported_names
                    )
                    st.markdown(
                        '<div class="panel" style="line-height:2.1">' + highlighted + '</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        '<span class="object-supported">Supported by available COCO annotations</span> '
                        '<span class="object-unsupported">Not found in available COCO annotations</span>',
                        unsafe_allow_html=True,
                    )
                    detail_rows = []
                    for item in mention_details:
                        name = str(item.get("object_name", ""))
                        detail_rows.append({
                            "Mention": item.get("matched_text", ""),
                            "COCO category": name,
                            "Evidence": "Supported" if name in supported_names else "Potentially unsupported",
                            "Character span": f"{item.get('start', '')}:{item.get('end', '')}",
                        })
                    st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
                elif result.get("annotation_available"):
                    st.info("No recognized COCO-category object mentions were found in this caption.")

                if unsupported_rate is not None:
                    st.caption(
                        "Unsupported mention rate = potentially unsupported object-mention occurrences / all recognized object-mention occurrences. "
                        "This is a COCO annotation-based, CHAIR-inspired diagnostic; it is not the official CHAIR metric."
                    )
                else:
                    st.caption("Unsupported mention rate is unavailable because annotations or recognized object mentions are missing.")

                supported_col, unsupported_col = st.columns(2)
                with supported_col:
                    st.markdown("**Found in available annotations**")
                    if supported:
                        st.success(", ".join(map(str, supported)))
                    else:
                        st.caption("No supported mentions identified.")
                with unsupported_col:
                    st.markdown("**Not found in available annotations**")
                    if unsupported:
                        st.warning(", ".join(map(str, unsupported)))
                    else:
                        st.caption("No potentially unsupported mentions identified.")

                with st.expander("All COCO annotations for this image"):
                    st.write(", ".join(map(str, annotated)) if annotated else "No annotation labels available.")

                original_text = object_result.get("original", "").strip()
                if original_text:
                    try:
                        all_categories = sorted(objects_df["object_name"].dropna().astype(str).unique().tolist())
                        omission = detect_object_omissions(
                            original_text,
                            object_result["caption"],
                            all_categories,
                        )
                        st.markdown("### Reference-assisted omission check")
                        if omission.get("has_object_omission"):
                            st.warning(
                                "Potentially omitted object mentions: "
                                + ", ".join(map(str, omission.get("omitted_objects", [])))
                            )
                        else:
                            st.success("No recognized object mentions were identified as omitted by this text-to-text comparison.")
                        st.caption(
                            "This compares the original and noisy captions. It does not independently inspect the image to identify missing objects."
                        )
                    except Exception as exc:
                        st.warning(f"Omission comparison could not be completed: {exc}")

                st.caption(
                    "This result is annotation-assisted evidence, not a confirmed hallucination verdict. "
                    "An unannotated object may still be present in the image."
                )

elif page == "Dataset Investigation":
    if st.button("Back to System Overview", use_container_width=False):
        _go_to("Overview & Analytics", "Overview")
        st.rerun()
    header(
        "DATASET SUMMARY",
        "Dataset Investigation",
        "A concise snapshot of the experimental dataset.",
    )
    total_pairs = len(df)
    total_images = df["image_id"].nunique() if "image_id" in df else 0
    clean_count = int((df["is_corrupted"] == 0).sum()) if "is_corrupted" in df else 3502
    corrupt_count = int((df["is_corrupted"] == 1).sum()) if "is_corrupted" in df else 1500
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Caption pairs", f"{total_pairs:,}")
    k2.metric("Images", f"{total_images:,}")
    k3.metric("Clean", f"{clean_count:,}")
    k4.metric("Synthetic corruptions", f"{corrupt_count:,}")
    st.markdown("**Dataset notes**  • COCO 2017 validation subset  • Split by image ID  • 1,500 synthetic corruptions")
    with st.expander("Explore score distributions and filters"):
        analysis_df = df.copy()
        if "noisy_clip_score" not in analysis_df:
            st.error("The dataset does not contain noisy_clip_score.")
        else:
            analysis_df["noisy_clip_score"] = pd.to_numeric(analysis_df["noisy_clip_score"], errors="coerce")
            filters = st.columns(3)
            split_filter = filters[0].selectbox(
                "Data split",
                ["All"] + sorted(analysis_df["split"].dropna().astype(str).unique().tolist()),
                key="invest_split",
            )
            corruption_filter = filters[1].selectbox(
                "Corruption type",
                ["All"] + sorted(analysis_df["corruption_type"].dropna().astype(str).unique().tolist()),
                key="invest_corruption",
            )
            gmm_filter = filters[2].selectbox(
                "GMM action",
                ["All"] + sorted(analysis_df["filter_decision"].dropna().astype(str).unique().tolist()),
                key="invest_gmm",
            )
            if split_filter != "All":
                analysis_df = analysis_df[analysis_df["split"].astype(str) == split_filter]
            if corruption_filter != "All":
                analysis_df = analysis_df[analysis_df["corruption_type"].astype(str) == corruption_filter]
            if gmm_filter != "All":
                analysis_df = analysis_df[analysis_df["filter_decision"].astype(str) == gmm_filter]
            analysis_df = analysis_df.dropna(subset=["noisy_clip_score"])

            st.caption(f"{len(analysis_df):,} rows match the selected filters.")
            if not analysis_df.empty:
                threshold = st.slider(
                    "Highlight scores at or below this threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(SWAP_THRESHOLD),
                    step=0.005,
                    key="invest_threshold",
                    help="This is an exploratory visual threshold. It does not alter saved predictions.",
                )
                analysis_df["threshold_group"] = np.where(
                    analysis_df["noisy_clip_score"] <= threshold,
                    f"At/below {threshold:.3f}",
                    f"Above {threshold:.3f}",
                )
                k1, k2, k3 = st.columns(3)
                k1.metric("Mean noisy CLIP", f"{analysis_df['noisy_clip_score'].mean():.4f}")
                k2.metric("Median noisy CLIP", f"{analysis_df['noisy_clip_score'].median():.4f}")
                k3.metric("At/below threshold", f"{(analysis_df['noisy_clip_score'] <= threshold).sum():,}")

                st.markdown("### Score distribution by corruption type")
                if "corruption_type" in analysis_df:
                    chart_data = analysis_df.groupby("corruption_type")["noisy_clip_score"].agg(["mean", "median", "count"]).sort_values("mean")
                    chart_long = chart_data.reset_index().melt(id_vars="corruption_type", value_vars=["mean", "median"], var_name="Statistic", value_name="CLIP score")
                    if PLOTLY_AVAILABLE:
                        fig = px.bar(
                            chart_long, x="CLIP score", y="corruption_type", color="Statistic",
                            barmode="group", orientation="h",
                            color_discrete_map={"mean": "#38bdf8", "median": "#2dd4bf"},
                            hover_data={"CLIP score": ":.4f", "corruption_type": True, "Statistic": True},
                        )
                        fig.update_traces(marker_line_width=0)
                        st.plotly_chart(plotly_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
                    else:
                        st.info("Install Plotly to enable interactive score distribution charts.")
                        st.dataframe(chart_data, use_container_width=True)
                    st.dataframe(
                        chart_data.rename(columns={"mean": "Mean score", "median": "Median score", "count": "Pairs"}),
                        use_container_width=True,
                    )

                st.markdown("### Inspect individual score records")
                table_cols = [
                    c for c in [
                        "image_id", "caption_id", "split", "corruption_type",
                        "filter_decision", "noisy_clip_score", "original_clip_score",
                        "noisy_caption",
                    ] if c in analysis_df.columns
                ]
                st.dataframe(
                    analysis_df[table_cols].sort_values("noisy_clip_score").head(300),
                    use_container_width=True,
                    hide_index=True,
                )
                inspect_indices = analysis_df.index.tolist()
                chosen_idx = st.selectbox(
                    "Open a record",
                    inspect_indices,
                    format_func=lambda i: (
                        f"Image {analysis_df.loc[i, 'image_id']} · "
                        f"Caption {analysis_df.loc[i, 'caption_id']} · "
                        f"score {analysis_df.loc[i, 'noisy_clip_score']:.3f}"
                    ),
                    key="invest_record",
                )
                chosen = analysis_df.loc[chosen_idx]
                a, b = st.columns([1, 1.2])
                with a:
                    p = image_path(chosen)
                    if p:
                        st.image(str(p), use_container_width=True)
                    else:
                        st.warning("Image path is unavailable.")
                with b:
                    st.metric("Noisy CLIP score", f"{chosen['noisy_clip_score']:.4f}")
                    st.write("**Original:**", chosen.get("original_caption", "—"))
                    st.write("**Noisy:**", chosen.get("noisy_caption", "—"))
                    st.write("**Corruption:**", chosen.get("corruption_type", "—"))
                    st.write("**GMM action:**", chosen.get("filter_decision", "—"))

                st.download_button(
                    "Download filtered investigation data",
                    analysis_df.to_csv(index=False).encode("utf-8"),
                    file_name="crossclean_dataset_investigation.csv",
                    mime="text/csv",
                )
            else:
                st.info("No records match these filters.")
elif page == "Experiment Playground":
    header(
        "08 / INTERACTIVE EXPERIMENTS",
        "Experiment Playground",
        "Adjust a CLIP threshold and evaluate how the swap detector behaves on a selected dataset split. These are exploratory recalculations, not the saved benchmark results.",
    )
    swap_df = D["swap"].copy()
    if swap_df.empty or not {"noisy_clip_score", "is_swap", "split"}.issubset(swap_df.columns):
        st.warning("Swap evaluation data is unavailable or missing required columns: noisy_clip_score, is_swap, split.")
    else:
        swap_df["noisy_clip_score"] = pd.to_numeric(swap_df["noisy_clip_score"], errors="coerce")
        swap_df["is_swap"] = pd.to_numeric(swap_df["is_swap"], errors="coerce")
        split_names = sorted(swap_df["split"].dropna().astype(str).unique().tolist())
        default_split = "test" if "test" in split_names else (split_names[-1] if split_names else "All")
        exp_split = st.selectbox(
            "Evaluation split",
            split_names,
            index=split_names.index(default_split) if default_split in split_names else 0,
            key="experiment_split",
        )
        eval_df = swap_df[swap_df["split"].astype(str) == exp_split].dropna(subset=["noisy_clip_score", "is_swap"]).copy()
        st.markdown(
            '<div class="panel"><b>Prediction rule</b><br><span class="muted">Predict POTENTIAL_SWAP when noisy CLIP similarity is less than or equal to the adjustable threshold. This is a controlled synthetic-swap evaluation, not a universal hallucination test.</span></div>',
            unsafe_allow_html=True,
        )
        exp_threshold = st.slider(
            "Swap detection threshold",
            min_value=0.0,
            max_value=0.6,
            value=float(SWAP_THRESHOLD),
            step=0.001,
            key="experiment_threshold",
        )

        if not eval_df.empty:
            y_true = eval_df["is_swap"].astype(int).to_numpy()
            y_pred = (eval_df["noisy_clip_score"].to_numpy() <= exp_threshold).astype(int)
            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            tn = int(((y_true == 0) & (y_pred == 0)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

            st.markdown("### Live metrics")
            m = st.columns(5)
            for col, label, value in zip(
                m,
                ["Accuracy", "Precision", "Recall", "F1 score", "Evaluated pairs"],
                [f"{accuracy:.2%}", f"{precision:.2%}", f"{recall:.2%}", f"{f1:.2%}", f"{len(eval_df):,}"],
            ):
                col.metric(label, value)

            st.markdown("### Confusion matrix")
            matrix = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=["Actual non-swap", "Actual swap"],
                columns=["Predicted non-swap", "Predicted swap"],
            )
            render_confusion_matrix([[tn, fp], [fn, tp]], ["Actual non-swap", "Actual swap"], ["Predicted non-swap", "Predicted swap"], "Live simulated confusion matrix")

            st.markdown("### Compare threshold with the original experiment")
            st.write(f"Original validation-selected threshold: **{SWAP_THRESHOLD:.6f}**")
            st.write(f"Current simulation threshold: **{exp_threshold:.3f}**")
            st.caption("Changing the threshold recalculates metrics on the selected split. For a fair final report, keep the threshold selected on validation data and report performance once on the held-out test split.")

            result_df = eval_df.copy()
            result_df["simulated_predicted_swap"] = y_pred
            result_df["simulation_threshold"] = exp_threshold
            st.download_button(
                "Download simulated predictions",
                result_df.to_csv(index=False).encode("utf-8"),
                file_name="crossclean_threshold_simulation.csv",
                mime="text/csv",
            )
        else:
            st.warning("No valid rows are available in this split.")

elif page == "Upload & Evaluate":
    header("01 / EVALUATION", "Upload & Evaluate",
           "Check how well one caption aligns with one image.")
    st.markdown("**Steps**  • Upload an image  • Enter its caption  • Select Evaluate")
    more_cols = st.columns(2)
    with more_cols[0]:
        if st.button("Model Performance", use_container_width=True):
            _go_to("Evaluation & Benchmarks", "Model Performance")
            st.rerun()
    with more_cols[1]:
        if st.button("Experiment Playground", use_container_width=True):
            _go_to("Evaluation & Benchmarks", "Experiment Playground")
            st.rerun()
    st.caption("These pages contain the reported benchmark metrics and threshold experiments.")
    st.markdown('<div class="panel"><b>Result guide</b><br><span class="muted">Higher cosine similarity means stronger CLIP alignment. It is not a confidence score or proof of factual correctness.</span></div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        upload = st.file_uploader("1. Upload image", type=["png", "jpg", "jpeg", "webp"], help="PNG, JPG or WEBP")
        preview = None
        if upload:
            try:
                preview = Image.open(upload).convert("RGB")
                st.image(preview, use_container_width=True)
            except Exception as e:
                st.error(f"Could not open image: {e}")
    with r:
        caption = st.text_area("2. Enter caption", placeholder="A brown dog running across a grassy field...", height=150)
        run = st.button("3. Evaluate match", type="primary", use_container_width=True, disabled=(preview is None or not caption.strip()))
    if run and preview is not None and caption.strip():
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            from torch.nn.functional import normalize

            processor, model = load_clip_model()
            with st.spinner("Calculating similarity…"):
                inputs = processor(images=preview, text=[caption.strip()], padding=True, truncation=True, max_length=77, return_tensors="pt")
                with torch.inference_mode():
                    image_out = model.get_image_features(pixel_values=inputs["pixel_values"])
                    text_out = model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
                    image_vec = normalize(image_out.pooler_output, dim=-1)
                    text_vec = normalize(text_out.pooler_output, dim=-1)
                    score = float((image_vec @ text_vec.T).item())
            st.divider()
            st.metric("Cosine similarity", f"{score:.4f}")
            similarity_gauge(score, "Uploaded image / caption similarity")
            st.write("This score compares the image and caption representations produced by CLIP. Use it as a comparison signal, not a standalone factuality decision.")
            st.caption(f"No universal pass/fail threshold is applied. The experimental swap threshold ({SWAP_THRESHOLD}) was selected for the controlled validation set and should not be transferred blindly to arbitrary images.")
        except Exception as e:
            st.error(f"CLIP evaluation failed: {e}")
            st.caption("Check PyTorch/Transformers installation and model availability.")

elif page == "Model Performance":
    header("04 / EVALUATION", "Model Performance",
           "Reported metrics from held-out test evaluations. Interpret each result alongside its evaluation setup.")
    st.markdown("### CLIP-based swap detection")
    st.caption("Threshold selected on validation data; metrics below are from the held-out test split.")
    c = st.columns(5)
    for col, label, value in zip(c, ["Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"], ["98.67%", "97.12%", "93.52%", "95.28%", "99.86%"]):
        col.metric(label, value)
    render_confusion_matrix([[639, 3], [7, 101]], ["Actual non-swap", "Actual swap"], ["Predicted non-swap", "Predicted swap"], "Held-out test confusion matrix")
    st.divider()
    st.markdown("### GMM filtering")
    c = st.columns(4)
    for col, label, value in zip(c, ["Test accuracy", "Corrupted precision", "Corrupted recall", "ROC-AUC"], ["65.33%", "45%", "83%", "83.02%"]):
        col.metric(label, value)
    st.caption("Binary evaluation maps REPAIR and DISCARD to corrupted; this loses the three-way decision detail.")
    render_confusion_matrix([[308, 222], [38, 182]], ["Actual clean", "Actual corrupted"], ["Predicted clean", "Predicted corrupted"], "Held-out test confusion matrix")
    st.divider()
    st.markdown("### Rule-based text anomaly detection")
    c = st.columns(4)
    for col, label, value in zip(c, ["Accuracy", "Precision", "Recall", "F1 score"], ["97.62%", "95.64%", "90.67%", "93.09%"]):
        col.metric(label, value)
    st.caption("Evaluated on clean, junk-inserted, and truncated captions; swaps were excluded.")
    st.divider()
    st.markdown("### Caption repair")
    if not D["repair_summary"].empty:
        st.dataframe(D["repair_summary"], use_container_width=True, hide_index=True)
    elif not D["repair"].empty:
        st.dataframe(D["repair"].head(100), use_container_width=True, hide_index=True)
    else:
        st.info("Repair CSV not found. Expected results/caption_repair_summary.csv or results/caption_repair_results.csv.")
    st.markdown("""
    Project-level repair results:
    - Exact recovery across all captions: **27.07%**
    - Successful attempted repairs: **53.56% (406/758)**
    - Word-distance reduction: **26.61%**
    - Clean captions modified: **44 (1.26%)**

    Truncation recovery uses the original caption as a reference. The system does not generate a replacement caption for swaps.
    """)
    st.divider()
    st.markdown("### GMM component means")
    st.dataframe(pd.DataFrame({"Decision":["DISCARD","REPAIR","KEEP"],"Mean CLIP score":[0.1536,0.2791,0.3203]}), use_container_width=True, hide_index=True)

st.divider()
st.markdown('<p class="muted" style="text-align:center;font-size:.75rem;">CROSSCLEAN AI · Research prototype · COCO 2017 · CLIP ViT-B/32</p>', unsafe_allow_html=True)
