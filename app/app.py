import streamlit as st
import numpy as np
from PIL import Image
import sys
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from scipy import ndimage, stats as scipy_stats
import cv2
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.pipeline import run_detection
from modules.temporal.compare import compute_growth
from modules.analysis.metrics import compute_metrics
from modules.ml.severity import classify_severity


# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StructuralEye · Crack Monitor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Design system ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Unbounded:wght@300;400;600;700&display=swap');

:root {
    --bg:       #08090b;
    --s1:       #0f1115;
    --s2:       #161a20;
    --s3:       #1e232c;
    --border:   #252c38;
    --border2:  #303844;
    --text:     #d8dce8;
    --muted:    #5a6478;
    --dim:      #3a4252;
    --accent:   #00e5ff;
    --accent2:  #ff6b35;
    --accent3:  #7fff6b;
    --good:     #3ddc84;
    --warn:     #ffb830;
    --danger:   #ff4757;
    --crit:     #ff1744;
}

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace !important;
    background: var(--bg) !important;
    color: var(--text) !important;
}
.stApp { background: var(--bg) !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--s1) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }
section[data-testid="stSidebar"] .stMarkdown p { font-size: .75rem !important; }

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0 !important; max-width: 1600px !important; }

/* ── Header ── */
.se-header {
    background: var(--s1);
    border-bottom: 1px solid var(--border);
    padding: 20px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0;
}
.se-logo {
    font-family: 'Unbounded', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    letter-spacing: -0.5px;
    color: var(--text);
}
.se-logo span { color: var(--accent); }
.se-tagline {
    font-size: .65rem;
    color: var(--muted);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 2px;
}
.se-status {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: .7rem;
    color: var(--muted);
}
.se-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--good);
    animation: blink 2s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }

/* ── Section headers ── */
.sec-head {
    font-family: 'Unbounded', sans-serif;
    font-size: .6rem;
    font-weight: 600;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: var(--accent);
    padding: 28px 0 12px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.sec-head::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}



/* ── Metric cards ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin-bottom: 20px;
}
.mc {
    background: var(--s1);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 16px 14px;
    position: relative;
    overflow: hidden;
    transition: border-color .2s, transform .15s;
    cursor: default;
}
.mc:hover { border-color: var(--border2); transform: translateY(-1px); }
.mc-accent-bar {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 12px 12px 0 0;
}
.mc-icon {
    font-size: 18px;
    margin-bottom: 10px;
    display: block;
}
.mc-label {
    font-size: .62rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 8px;
    font-weight: 500;
}
.mc-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 500;
    line-height: 1;
    letter-spacing: -1px;
}
.mc-sub {
    font-size: .62rem;
    color: var(--muted);
    margin-top: 6px;
    font-family: 'JetBrains Mono', monospace;
}
.mc-delta {
    font-size: .65rem;
    margin-top: 5px;
    display: flex;
    align-items: center;
    gap: 3px;
}

/* ── Severity badge ── */
.sev {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: .68rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}
.sev-NONE     { background:var(--good-lo);   color:var(--good);   border:1px solid #1a4d2e; }
.sev-LOW      { background:var(--warn-lo);   color:var(--warn);   border:1px solid #4d3206; }
.sev-MEDIUM   { background:#2d1f06;          color:#fb923c;       border:1px solid #7c3f10; }
.sev-HIGH     { background:var(--danger-lo); color:var(--danger); border:1px solid #7f1d1d; }
.sev-CRITICAL { background:var(--crit-lo);   color:var(--crit);   border:1px solid #7f0020;
                animation: pulse 1.5s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.55} }

/* ── Image cards ── */
.img-card {
    background: var(--s1);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}
.img-card-header {
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    font-size: .65rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Pipeline health bar ── */
.pipeline-bar {
    display: flex;
    align-items: center;
    gap: 6px;
    margin: 12px 0 20px;
    padding: 12px 16px;
    background: var(--s1);
    border: 1px solid var(--border);
    border-radius: 10px;
}
.pipe-step {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: .65rem;
    color: var(--muted);
    font-family: 'JetBrains Mono', monospace;
}
.pipe-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
}
.pipe-arrow { color: var(--border2); font-size: .7rem; }

/* ── Risk gauge ── */
.risk-gauge-wrap {
    background: var(--s2);
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
    margin-top: 6px;
}
.risk-gauge-bar {
    height: 100%;
    border-radius: 6px;
    transition: width .8s ease;
}

/* ── Info panel ── */
.info-panel {
    background: var(--s2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    font-size: .75rem;
    line-height: 1.7;
    color: var(--muted);
}

/* ── Stat table ── */
.stat-table { width: 100%; border-collapse: collapse; }
.stat-table tr { border-bottom: 1px solid var(--border); }
.stat-table tr:last-child { border-bottom: none; }
.stat-table td { padding: 9px 0; font-size: .78rem; }
.stat-table td:first-child { color: var(--muted); }
.stat-table td:last-child {
    text-align: right;
    font-weight: 500;
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
}

/* ── Checklist ── */
.checklist-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 9px 0;
    border-bottom: 1px solid var(--border);
    font-size: .75rem;
}
.checklist-item:last-child { border-bottom: none; }
.check-icon {
    width: 18px; height: 18px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 10px;
    flex-shrink: 0;
    margin-top: 1px;
}
.check-ok   { background: var(--good-lo);   color: var(--good);   }
.check-warn { background: var(--warn-lo);   color: var(--warn);   }
.check-fail { background: var(--danger-lo); color: var(--danger); }

/* ── Timeline chip ── */
.tl-chip {
    background: var(--s2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 12px;
    text-align: center;
    transition: border-color .2s;
}
.tl-chip:hover { border-color: var(--border2); }
.tl-chip-label {
    font-size: .58rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
    font-family: 'JetBrains Mono', monospace;
}
.tl-chip-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1rem;
    font-weight: 600;
}
.delta-up   { color: var(--danger); font-size: .62rem; margin-top: 4px; }
.delta-down { color: var(--good);   font-size: .62rem; margin-top: 4px; }
.delta-flat { color: var(--muted);  font-size: .62rem; margin-top: 4px; }

/* ── Upload zone ── */
.upload-zone {
    border: 1.5px dashed var(--border2);
    border-radius: 16px;
    padding: 72px 40px;
    text-align: center;
    background: var(--s1);
    margin: 20px 0;
}
.upload-icon {
    font-size: 2.8rem;
    color: var(--dim);
    margin-bottom: 18px;
    display: block;
}
.upload-title {
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--text);
    margin-bottom: 8px;
}
.upload-sub { font-size: .68rem; color: var(--muted); letter-spacing: 1px; }
.upload-sub span { color: var(--accent); }

/* Streamlit overrides */
.stProgress > div > div { background: var(--accent) !important; }
.stButton > button {
    background: transparent !important;
    color: var(--accent) !important;
    border: 1px solid var(--accent-lo) !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: .7rem !important;
    letter-spacing: .5px !important;
    padding: 8px 20px !important;
    transition: all .2s !important;
}
.stButton > button:hover {
    background: var(--accent-lo) !important;
    border-color: var(--accent) !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: var(--s1) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
    border-radius: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: .7rem !important;
    letter-spacing: .5px !important;
    padding: 12px 22px !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
    transition: color .2s !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
    background: transparent !important;
}
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 10px !important; }
div[data-testid="stExpander"] {
    background: var(--s1) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
.stSlider > div > div > div { background: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
SEV_ORDER = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
SEV_COLOR = {
    "NONE":     "#22c55e",
    "LOW":      "#f59e0b",
    "MEDIUM":   "#fb923c",
    "HIGH":     "#ef4444",
    "CRITICAL": "#ff1744"
}
SEV_ICON = {"NONE": "✓", "LOW": "△", "MEDIUM": "▲", "HIGH": "⬟", "CRITICAL": "⬟"}

# ── Helpers ────────────────────────────────────────────────────────────────────
def dark_fig(w=6, h=3.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor('#0e1014')
    ax.set_facecolor('#070809')
    for sp in ax.spines.values():
        sp.set_edgecolor('#1f2535')
    ax.tick_params(colors='#4f5a72', labelsize=7)
    ax.xaxis.label.set_color('#4f5a72')
    ax.yaxis.label.set_color('#4f5a72')
    ax.title.set_color('#e2e6f0')
    return fig, ax

def dark_fig_multi(rows, cols, w=12, h=4):
    fig, axes = plt.subplots(rows, cols, figsize=(w, h))
    fig.patch.set_facecolor('#0e1014')
    for ax in (axes.flat if hasattr(axes, 'flat') else [axes]):
        ax.set_facecolor('#070809')
        for sp in ax.spines.values():
            sp.set_edgecolor('#1f2535')
        ax.tick_params(colors='#4f5a72', labelsize=7)
        ax.xaxis.label.set_color('#4f5a72')
        ax.yaxis.label.set_color('#4f5a72')
        ax.title.set_color('#e2e6f0')
    return fig, axes

def sev_badge(sev):
    icon = SEV_ICON.get(sev, "●")
    return f"<span class='sev sev-{sev}'>{icon} {sev}</span>"

def risk_score(m):
    area_s  = min(m.get('area', 0) / 50000 * 40, 40)
    width_s = min(m.get('max_width', 0) / 20 * 30, 30)
    len_s   = min(m.get('length', 0) / 500 * 30, 30)
    return round(area_s + width_s + len_s, 1)

def risk_color(score):
    if score < 25: return "#22c55e"
    if score < 50: return "#f59e0b"
    if score < 75: return "#fb923c"
    return "#ef4444"

def confidence_score(m, mask):
    """Estimate detection confidence based on crack morphology."""
    area = m.get('area', 0)
    max_w = m.get('max_width', 0)
    mean_w = m.get('mean_width', 0)
    if area == 0:
        return 0.0
    # High confidence when crack is thin (small width ratio) and large enough
    width_ratio = mean_w / (max_w + 1e-5)
    area_conf   = min(area / 5000, 1.0)
    thin_conf   = 1.0 - min(width_ratio, 1.0)
    return round((area_conf * 0.6 + thin_conf * 0.4) * 100, 1)

def orientation_from_mask(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        return None
    if len(xs) > 3000:
        idx = np.random.choice(len(xs), 3000, replace=False)
        xs, ys = xs[idx], ys[idx]
    pts = np.column_stack([xs, ys]).astype(np.float32)
    _, ev = cv2.PCACompute(pts, mean=None)
    return float(np.degrees(np.arctan2(ev[0, 1], ev[0, 0])) % 180)

def skeleton_length(mask):
    bw = (mask > 0).astype(np.uint8)
    if bw.sum() == 0:
        return 0
    dist = ndimage.distance_transform_edt(bw)
    return int((dist >= max(dist.max() * 0.15, 1.0)).sum())




def build_checklist(m, sev, rm):
    """Generate an inspection checklist based on metrics."""
    checks = []
    area = m.get('area', 0)
    mw   = m.get('max_width', 0)
    rs   = rm.get('risk_score', 0)
    branch = rm.get('branch_pts', 0)

    checks.append(("Crack detected",         "ok"   if area > 0   else "fail",
                   f"{area:,} px² total area"))
    checks.append(("Width within safe range", "ok"   if mw < 5    else "warn" if mw < 12 else "fail",
                   f"Max width {mw:.1f}px — {'safe' if mw < 5 else 'monitor' if mw < 12 else 'exceeds threshold'}"))
    checks.append(("Risk score acceptable",   "ok"   if rs < 40   else "warn" if rs < 70 else "fail",
                   f"Score {rs:.0f}/100"))
    
    checks.append(("Severity assessment",     "ok"   if sev in ("NONE","LOW") else "warn" if sev == "MEDIUM" else "fail",
                   f"Classified as {sev}"))
    checks.append(("Immediate action required","fail" if sev == "CRITICAL" else "warn" if sev == "HIGH" else "ok",
                   "Yes — contact structural engineer" if sev in ("CRITICAL","HIGH") else "No — routine monitoring"))
    return checks

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='se-header'>
  <div>
    <div class='se-logo'><span>Structural</span>Eye</div>
    <div class='se-tagline'>Automated Crack Monitoring System</div>
  </div>
  <div class='se-header-right'>
    <div class='se-status'>
      <div class='se-dot'></div>
      System Online · v2.0
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 0 10px;font-size:.65rem;font-weight:600;
    letter-spacing:2px;color:#3b82f6;text-transform:uppercase;
    font-family:"JetBrains Mono",monospace;'>Configuration</div>
    """, unsafe_allow_html=True)

    st.markdown("**Display**")
    show_heatmap    = st.checkbox("Density heatmap",     True)
    show_growth     = st.checkbox("Growth overlay",      True)
    show_risk       = st.checkbox("Risk assessment",     True)
    show_checklist  = st.checkbox("Inspection checklist",True)
    show_pipeline   = st.checkbox("Pipeline status",     True)

    st.markdown("---")
    st.markdown("**Warning thresholds**")
    area_warn   = st.slider("Area (px²)",   100, 10000, 1000)
    width_warn  = st.slider("Width (px)",   1,   50,    8)
    growth_warn = st.slider("Growth (px²)", 10,  5000,  200)

    st.markdown("---")
    st.markdown("**Overlay colour**")
    overlay_color = st.selectbox("Crack highlight", ["Red", "Blue", "Green", "Yellow"])
    color_map = {"Red": [255,0,0], "Blue": [0,100,255], "Green": [0,255,100], "Yellow": [255,220,0]}
    crack_color = color_map[overlay_color]

    st.markdown("---")
    st.markdown("**Export**")
    export_format = st.radio("Format", ["CSV", "JSON"], horizontal=True, label_visibility="collapsed")

# ── Upload ─────────────────────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "upload",
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True,
    label_visibility="collapsed"
)

if not uploaded_files:
    st.markdown("""
    <div class='upload-zone'>
      <span class='upload-icon'>◈</span>
      <div class='upload-title'>Drop images here to begin analysis</div>
      <div class='upload-sub'>
        Single image · Full crack analysis with risk score and checklist<br>
        Multiple images · Time-series dashboard with growth tracking<br>
        Supported: JPG · PNG · JPEG
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Pipeline status bar ────────────────────────────────────────────────────────
if show_pipeline:
    st.markdown("""
    <div class='pipeline-bar'>
      <span class='pipe-step'><span class='pipe-dot' style='background:#22c55e;'></span>Preprocess</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#22c55e;'></span>Denoise</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#22c55e;'></span>CLAHE</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#22c55e;'></span>Canny edges</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#22c55e;'></span>Morphology</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#22c55e;'></span>Filter</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#3b82f6;'></span>Metrics</span>
      <span class='pipe-arrow'>›</span>
      <span class='pipe-step'><span class='pipe-dot' style='background:#a855f7;'></span>Severity</span>
    </div>
    """, unsafe_allow_html=True)

# ── Process images ─────────────────────────────────────────────────────────────
masks, overlays, metrics_list, severity_list, images = [], [], [], [], []
rich_metrics = []

prog = st.progress(0, text="Initialising pipeline…")
for i, file in enumerate(uploaded_files):
    prog.progress((i + 0.1) / len(uploaded_files), text=f"Processing {file.name}…")
    image = Image.open(file).convert("RGB")
    img   = np.array(image)
    mask, overlay_raw = run_detection(img)

    # Apply chosen overlay colour
    overlay = img.copy()
    overlay[mask == 255] = crack_color

    m   = compute_metrics(mask)
    m["risk_score"] = risk_score(m)
    sev = classify_severity(m)

    skel   = skeleton_length(mask)
    conf   = confidence_score(m, mask)
    risk   = risk_score(m) if show_risk else None

    masks.append(mask)
    overlays.append(overlay)
    metrics_list.append(m)
    severity_list.append(sev)
    images.append(img)
    rich_metrics.append({
        **m,
        "severity":        sev,
        "skeleton_length": skel,
        "risk_score":      risk,
        "confidence":      conf,
        "filename":        file.name,
    })

prog.progress(1.0, text="Complete")
prog.empty()

n = len(uploaded_files)

# ══════════════════════════════════════════════════════════════════════════════
# SINGLE IMAGE
# ══════════════════════════════════════════════════════════════════════════════
if n == 1:
    rm   = rich_metrics[0]
    img  = images[0]
    ov   = overlays[0]
    mask = masks[0]
    sev  = severity_list[0]
    m    = metrics_list[0]

    rs   = rm.get("risk_score", 0) or 0
    conf = rm.get("confidence", 0) or 0
    rc   = "danger" if rs > 75 else "warn" if rs > 40 else "good"
    sc   = "danger" if sev in ("HIGH","CRITICAL") else "warn" if sev == "MEDIUM" else "good"
    ac   = "danger" if m.get("area",0) > area_warn else "warn" if m.get("area",0) > area_warn*0.5 else "accent"
    wc   = "danger" if m.get("max_width",0) > width_warn else "warn" if m.get("max_width",0) > width_warn*0.5 else "accent"

    sev_col   = {"good":"#22c55e","warn":"#f59e0b","danger":"#ef4444","accent":"#3b82f6"}
    bar_color = {"good":"#22c55e","warn":"#f59e0b","danger":"#ef4444","accent":"#3b82f6"}

    st.markdown("<div class='sec-head'><span class='sec-head-accent'>◈</span> Overview</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='metric-grid'>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:{SEV_COLOR.get(sev,"#3b82f6")};'></div>
        <span class='mc-icon'>⬟</span>
        <div class='mc-label'>Severity</div>
        <div class='mc-value' style='font-size:1rem;color:{SEV_COLOR.get(sev,"#3b82f6")};'>{sev}</div>
        <div class='mc-sub'>{sev_badge(sev)}</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:{sev_col[ac]};'></div>
        <span class='mc-icon'>▦</span>
        <div class='mc-label'>Crack area</div>
        <div class='mc-value' style='color:{sev_col[ac]};'>{m.get("area",0):,}</div>
        <div class='mc-sub'>pixels²</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:#3b82f6;'></div>
        <span class='mc-icon'>⌇</span>
        <div class='mc-label'>Skeleton length</div>
        <div class='mc-value' style='color:#3b82f6;'>{rm["skeleton_length"]:,}</div>
        <div class='mc-sub'>px along axis</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:{sev_col[wc]};'></div>
        <span class='mc-icon'>↔</span>
        <div class='mc-label'>Max width</div>
        <div class='mc-value' style='color:{sev_col[wc]};'>{m.get("max_width",0):.1f}</div>
        <div class='mc-sub'>px estimated</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:{risk_color(rs)};'></div>
        <span class='mc-icon'>◎</span>
        <div class='mc-label'>Risk score</div>
        <div class='mc-value' style='color:{risk_color(rs)};'>{rs:.0f}<span style='font-size:.9rem;color:#4f5a72;'>/100</span></div>
        <div class='mc-sub'>composite index</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Secondary metrics row
    st.markdown(f"""
    <div style='display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:20px;'>
      <div class='mc' style='padding:12px 14px;'>
        <div class='mc-label'>Confidence</div>
        <div class='mc-value' style='font-size:1.1rem;color:#14b8a6;'>{conf:.0f}%</div>
        <div class='risk-gauge-wrap'><div class='risk-gauge-bar' style='width:{conf}%;background:#14b8a6;'></div></div>
      </div>
      
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──
    tab1, tab2, tab3, tab4 = st.tabs([
        "◈  Visual",
        "◎  Metrics",
        "⬟  Checklist",
        "▦  Report",
    ])

    with tab1:
        st.markdown("<div class='sec-head'><span class='sec-head-accent'>◈</span> Detection output</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='img-card'><div class='img-card-header'><span>Original</span><span>input</span></div></div>", unsafe_allow_html=True)
            st.image(img, width="content")
        with c2:
            st.markdown(f"<div class='img-card'><div class='img-card-header'><span>Crack overlay</span>{sev_badge(sev)}</div></div>", unsafe_allow_html=True)
            st.image(ov, width="content")

        if show_heatmap and mask.sum() > 0:
            st.markdown("<div class='sec-head'><span class='sec-head-accent'>◈</span> Crack density heatmap</div>", unsafe_allow_html=True)
            c3, c4 = st.columns([1, 1])
            with c3:
                bl = cv2.GaussianBlur(mask.astype(np.float32), (51, 51), 0)
                nm = cv2.normalize(bl, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                hm = cv2.cvtColor(cv2.applyColorMap(nm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
                st.markdown("<div class='img-card'><div class='img-card-header'><span>Inferno density map</span><span>brighter = denser</span></div></div>", unsafe_allow_html=True)
                st.image(hm, width="content")

                # Turbo heatmap for comparison
                

    with tab2:
        st.markdown("<div class='sec-head'><span class='sec-head-accent'>◎</span> Morphological profile</div>", unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1:
            fig, ax = dark_fig()
            ys, xs_c = np.where(mask > 0)
            if len(xs_c) > 0:
                dist_t   = ndimage.distance_transform_edt(mask > 0)
                widths_t = dist_t[mask > 0] * 2
                ax.hist(widths_t, bins=30, color='#3b82f6', edgecolor='#1f2535', alpha=.9)
                ax.axvline(m.get('mean_width', 0), color='#f59e0b', lw=1.5, ls='--',
                           label=f"Mean {m.get('mean_width',0):.1f}px")
                ax.axvline(m.get('max_width', 0),  color='#ef4444', lw=1.5, ls='--',
                           label=f"Max {m.get('max_width',0):.1f}px")
                ax.legend(fontsize=7, facecolor='#0e1014', edgecolor='#1f2535', labelcolor='#e2e6f0')
            ax.set_title("Width distribution", fontsize=9, pad=8)
            ax.set_xlabel("Width (px)", fontsize=8)
            ax.set_ylabel("Frequency", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig, transparent=True)
            plt.close()

        with g2:
            fig, ax = dark_fig()
            ys, xs_c = np.where(mask > 0)
            if len(xs_c) > 0:
                gray_img    = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                intensities = gray_img[ys, xs_c]
                ax.hist(intensities, bins=30, color='#14b8a6', edgecolor='#1f2535', alpha=.9)
                ax.axvline(intensities.mean(), color='#f59e0b', lw=1.5, ls='--',
                           label=f"Mean {intensities.mean():.0f}")
                ax.legend(fontsize=7, facecolor='#0e1014', edgecolor='#1f2535', labelcolor='#e2e6f0')
            ax.set_title("Crack pixel intensity", fontsize=9, pad=8)
            ax.set_xlabel("Intensity (0–255)", fontsize=8)
            ax.set_ylabel("Frequency", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig, transparent=True)
            plt.close()

        if show_risk:
            st.markdown("<div class='sec-head'><span class='sec-head-accent'>◎</span> Risk breakdown</div>", unsafe_allow_html=True)
            components = {
                "Area contribution":   min(m.get('area', 0) / 50000 * 100, 100),
                "Width contribution":  min(m.get('max_width', 0) / 20 * 100, 100),
                "Length contribution": min(m.get('length', 0) / 500 * 100, 100),
            }
            for label, val in components.items():
                col = risk_color(val)
                st.markdown(f"""
                <div style='margin-bottom:14px;'>
                  <div style='display:flex;justify-content:space-between;font-size:.72rem;
                  color:#4f5a72;margin-bottom:5px;font-family:"JetBrains Mono",monospace;'>
                    <span>{label}</span>
                    <span style='color:{col};font-weight:600;'>{val:.1f}%</span>
                  </div>
                  <div class='risk-gauge-wrap'>
                    <div class='risk-gauge-bar' style='width:{val}%;background:{col};'></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    with tab3:
        if show_checklist:
            st.markdown("<div class='sec-head'><span class='sec-head-accent'>⬟</span> Inspection checklist</div>", unsafe_allow_html=True)
            checks = build_checklist(m, sev, rm)
            icon_map = {"ok": ("✓","check-ok"), "warn": ("!","check-warn"), "fail": ("✕","check-fail")}
            st.markdown("<div class='img-card' style='padding:16px 20px;'>", unsafe_allow_html=True)
            for label, status, detail in checks:
                icon_char, icon_cls = icon_map[status]
                st.markdown(f"""
                <div class='checklist-item'>
                  <div class='check-icon {icon_cls}'>{icon_char}</div>
                  <div>
                    <div style='font-size:.78rem;font-weight:500;color:#e2e6f0;margin-bottom:2px;'>{label}</div>
                    <div style='font-size:.68rem;color:#4f5a72;font-family:"JetBrains Mono",monospace;'>{detail}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Recommendation box
            if sev in ("CRITICAL", "HIGH"):
                rec_color = "#ef4444"
                rec_bg    = "#2d0f0f"
                rec_text  = "Immediate structural inspection required. Do not occupy the area until assessed by a qualified structural engineer."
            elif sev == "MEDIUM":
                rec_color = "#fb923c"
                rec_bg    = "#2d1f06"
                rec_text  = "Schedule a structural inspection within 30 days. Monitor crack progression weekly."
            elif sev == "LOW":
                rec_color = "#f59e0b"
                rec_bg    = "#2d1f06"
                rec_text  = "Minor crack detected. Monitor monthly. No immediate action required."
            else:
                rec_color = "#22c55e"
                rec_bg    = "#0d2d1a"
                rec_text  = "No significant crack detected. Routine monitoring schedule applies."

            st.markdown(f"""
            <div style='margin-top:16px;padding:14px 18px;background:{rec_bg};
            border:1px solid {rec_color}40;border-radius:10px;border-left:3px solid {rec_color};'>
              <div style='font-size:.65rem;letter-spacing:2px;text-transform:uppercase;
              color:{rec_color};margin-bottom:6px;font-family:"JetBrains Mono",monospace;
              font-weight:600;'>Recommendation</div>
              <div style='font-size:.78rem;color:#e2e6f0;line-height:1.6;'>{rec_text}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Enable 'Inspection checklist' in the sidebar.")

    with tab4:
        st.markdown("<div class='sec-head'><span class='sec-head-accent'>▦</span> Full inspection report</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='background:var(--s1);border:1px solid var(--border);border-radius:10px;padding:20px 24px;'>
          <table class='stat-table'>
            <tr><td>File</td><td>{rm['filename']}</td></tr>
            <tr><td>Severity</td><td>{sev}</td></tr>
            <tr><td>Risk score</td><td>{rs:.1f} / 100</td></tr>
            <tr><td>Crack area</td><td>{m.get('area',0):,} px²</td></tr>
            <tr><td>Skeleton length</td><td>{rm['skeleton_length']:,} px</td></tr>
            <tr><td>Mean width</td><td>{m.get('mean_width',0):.2f} px</td></tr>
            <tr><td>Max width</td><td>{m.get('max_width',0):.2f} px</td></tr>
          </table>
        </div>
        """, unsafe_allow_html=True)

        df_report = pd.DataFrame([rm])
        csv = df_report.to_csv(index=False).encode()
        st.download_button("⬇ Download report (CSV)", csv, "crack_report.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# MULTI-IMAGE
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("<div class='sec-head'><span class='sec-head-accent'>◈</span> Time-series overview</div>", unsafe_allow_html=True)

    chip_cols = st.columns(min(n, 6))
    for i, rm in enumerate(rich_metrics):
        with chip_cols[i % 6]:
            prev_cov = rich_metrics[i-1].get('area', 0) if i > 0 else None
            curr_cov = rm.get('area', 0)
            if prev_cov is not None:
                diff       = curr_cov - prev_cov
                delta_cls  = "delta-up" if diff > 0 else "delta-down"
                delta_text = f"{'▲' if diff > 0 else '▼'} {abs(diff):,} px²"
            else:
                delta_cls, delta_text = "delta-flat", "baseline"
            st.markdown(f"""
            <div class='tl-chip'>
              <div class='tl-chip-label'>Image {i+1}</div>
              <div class='tl-chip-val' style='color:{SEV_COLOR[rm["severity"]]};'>{rm['severity']}</div>
              <div style='font-size:.62rem;color:#4f5a72;margin:4px 0;font-family:"JetBrains Mono",monospace;'>
                {curr_cov:,} px²
              </div>
              <div class='{delta_cls}'>{delta_text}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    areas  = [rm['area'] for rm in rich_metrics]
    widths = [rm['max_width'] for rm in rich_metrics]
    risks  = [rm['risk_score'] for rm in rich_metrics if rm['risk_score'] is not None]
    total_growth = sum(
        int((compute_growth(masks[i-1], masks[i]) > 0).sum())
        for i in range(1, n)
    )
    peak_sev = max(rich_metrics, key=lambda r: SEV_ORDER[r['severity']])
    baseline   = areas[0] if areas[0] > 0 else 1
    pct_change = (areas[-1] - areas[0]) / baseline * 100
    if abs(pct_change) < 10:
        trend = "→ Stable"
    elif pct_change > 0:
        trend = "▲ Worsening"
    else:
        trend = "▼ Improving"
    trend_c = "#ef4444" if "Wors" in trend else "#22c55e" if "Impr" in trend else "#4f5a72"

    st.markdown(f"""
    <div class='metric-grid'>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:{SEV_COLOR[peak_sev["severity"]]};'></div>
        <span class='mc-icon'>⬟</span>
        <div class='mc-label'>Peak severity</div>
        <div class='mc-value' style='font-size:1rem;color:{SEV_COLOR[peak_sev["severity"]]};'>
          {peak_sev['severity']}
        </div>
        <div class='mc-sub'>Image {rich_metrics.index(peak_sev)+1}</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:#f59e0b;'></div>
        <span class='mc-icon'>▦</span>
        <div class='mc-label'>Max area seen</div>
        <div class='mc-value' style='color:#f59e0b;'>{max(areas):,}</div>
        <div class='mc-sub'>px² at peak</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:#3b82f6;'></div>
        <span class='mc-icon'>↑</span>
        <div class='mc-label'>Total growth</div>
        <div class='mc-value' style='color:#3b82f6;'>{total_growth:,}</div>
        <div class='mc-sub'>new crack px</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:#14b8a6;'></div>
        <span class='mc-icon'>↔</span>
        <div class='mc-label'>Max width</div>
        <div class='mc-value' style='color:#14b8a6;'>{max(widths):.1f}</div>
        <div class='mc-sub'>px at widest</div>
      </div>
      <div class='mc'>
        <div class='mc-accent-bar' style='background:{trend_c};'></div>
        <span class='mc-icon'>◎</span>
        <div class='mc-label'>Trend</div>
        <div class='mc-value' style='font-size:1rem;color:{trend_c};'>{trend}</div>
        <div class='mc-sub'>first → last</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    tt1, tt2, tt3, tt4 = st.tabs([
        "◎  Trend charts",
        "◈  Detections",
        "↑  Growth maps",
        "▦  Data table",
    ])

    xs = list(range(1, n + 1))

    with tt1:
        st.markdown("<div class='sec-head'><span class='sec-head-accent'>◎</span> Crack progression</div>", unsafe_allow_html=True)
        fig, axes = dark_fig_multi(2, 2, w=12, h=7)
        ax = axes.flat

        ax[0].plot(xs, areas, color='#3b82f6', marker='o', lw=2, ms=6)
        ax[0].fill_between(xs, areas, alpha=.1, color='#3b82f6')
        ax[0].axhline(area_warn, color='#fb923c', lw=1, ls='--', alpha=.7, label=f"Warn {area_warn}")
        ax[0].set_title("Crack area over time", fontsize=9, pad=8)
        ax[0].set_xlabel("Image #", fontsize=8)
        ax[0].set_ylabel("px²", fontsize=8)
        ax[0].legend(fontsize=7, facecolor='#0e1014', edgecolor='#1f2535', labelcolor='#e2e6f0')
        ax[0].yaxis.set_major_locator(MaxNLocator(integer=True))

        ax[1].plot(xs, widths, color='#14b8a6', marker='s', lw=2, ms=6)
        ax[1].fill_between(xs, widths, alpha=.1, color='#14b8a6')
        ax[1].axhline(width_warn, color='#ef4444', lw=1, ls='--', alpha=.7, label=f"Warn {width_warn}px")
        ax[1].set_title("Max width over time", fontsize=9, pad=8)
        ax[1].set_xlabel("Image #", fontsize=8)
        ax[1].set_ylabel("px", fontsize=8)
        ax[1].legend(fontsize=7, facecolor='#0e1014', edgecolor='#1f2535', labelcolor='#e2e6f0')

        sev_vals = [SEV_ORDER[rm['severity']] for rm in rich_metrics]
        ax[2].bar(xs, sev_vals,
                  color=[SEV_COLOR[rm['severity']] for rm in rich_metrics],
                  edgecolor='#1f2535', lw=.5, alpha=.9)
        for xi, sv in zip(xs, rich_metrics):
            ax[2].text(xi, SEV_ORDER[sv['severity']] + 0.08, sv['severity'],
                       ha='center', va='bottom', fontsize=6,
                       color=SEV_COLOR[sv['severity']], fontfamily='monospace')
        ax[2].set_yticks([0,1,2,3,4])
        ax[2].set_yticklabels(["NONE","LOW","MED","HIGH","CRIT"], fontsize=7)
        ax[2].set_title("Severity over time", fontsize=9, pad=8)
        ax[2].set_xlabel("Image #", fontsize=8)

        if risks:
            ax[3].plot(xs[:len(risks)], risks, color='#a855f7', marker='^', lw=2, ms=6)
            ax[3].fill_between(xs[:len(risks)], risks, alpha=.1, color='#a855f7')
            ax[3].axhline(50, color='#f59e0b', lw=1, ls='--', alpha=.7, label="Moderate 50")
            ax[3].axhline(75, color='#ef4444', lw=1, ls='--', alpha=.7, label="High 75")
            ax[3].set_title("Composite risk score", fontsize=9, pad=8)
            ax[3].set_xlabel("Image #", fontsize=8)
            ax[3].set_ylabel("Score /100", fontsize=8)
            ax[3].legend(fontsize=7, facecolor='#0e1014', edgecolor='#1f2535', labelcolor='#e2e6f0')
            ax[3].set_ylim(0, 105)

        plt.tight_layout(pad=2)
        st.pyplot(fig, transparent=True)
        plt.close()

    with tt2:
        st.markdown("<div class='sec-head'><span class='sec-head-accent'>◈</span> Detection overlays</div>", unsafe_allow_html=True)
        cpr = min(n, 3)
        for row in range((n + cpr - 1) // cpr):
            rcols = st.columns(cpr)
            for ci in range(cpr):
                ii = row * cpr + ci
                if ii >= n: break
                rm  = rich_metrics[ii]
                sev = rm['severity']
                with rcols[ci]:
                    st.markdown(f"""
                    <div class='img-card'>
                      <div class='img-card-header'>
                        <span>Image {ii+1} · {rm['filename'][:28]}</span>
                        {sev_badge(sev)}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.image(overlays[ii], width="content")
                    rs_i = rm.get('risk_score') or 0
                    st.markdown(f"""
                    <div style='display:flex;gap:14px;padding:8px 2px;font-size:.65rem;
                    color:#4f5a72;font-family:"JetBrains Mono",monospace;'>
                      <span>Area: {rm['area']:,}px²</span>
                      <span>W: {rm['max_width']:.1f}px</span>
                      <span>Risk: {rs_i:.0f}/100</span>
                      <span>Conf: {rm.get('confidence',0):.0f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

    with tt3:
        if not show_growth:
            st.info("Enable 'Growth overlay' in the sidebar.")
        elif n < 2:
            st.info("Upload at least 2 images for growth analysis.")
        else:
            st.markdown("<div class='sec-head'><span class='sec-head-accent'>↑</span> Crack growth maps</div>", unsafe_allow_html=True)
            growth_vals = []
            cpr = min(n - 1, 3)
            for row in range(((n-1) + cpr - 1) // cpr):
                rcols = st.columns(cpr)
                for ci in range(cpr):
                    ii = row * cpr + ci + 1
                    if ii >= n: break
                    growth = compute_growth(masks[ii-1], masks[ii])
                    gp     = int((growth > 0).sum())
                    growth_vals.append(gp)
                    with rcols[ci]:
                        flag_c = "#ef4444" if gp > growth_warn else "#f59e0b" if gp > growth_warn*0.5 else "#22c55e"
                        st.markdown(f"""
                        <div style='font-size:.65rem;color:#4f5a72;margin-bottom:4px;
                        font-family:"JetBrains Mono",monospace;'>
                          Image {ii} → {ii+1} ·
                          <span style='color:{flag_c};'>{gp:,} new px</span>
                        </div>
                        """, unsafe_allow_html=True)
                        st.image(growth, width="content")

            if len(growth_vals) > 1:
                st.markdown("<div class='sec-head'><span class='sec-head-accent'>↑</span> Growth rate</div>", unsafe_allow_html=True)
                fig, ax = dark_fig(10, 3)
                gx = list(range(2, len(growth_vals) + 2))
                ax.bar(gx, growth_vals,
                       color=['#ef4444' if g > growth_warn else '#f59e0b' if g > growth_warn*0.5 else '#22c55e'
                              for g in growth_vals],
                       edgecolor='#1f2535', lw=.5, alpha=.9)
                ax.axhline(growth_warn, color='#fb923c', lw=1.2, ls='--', label=f"Threshold {growth_warn}")
                ax.set_xlabel("Image pair", fontsize=8)
                ax.set_ylabel("New crack pixels", fontsize=8)
                ax.set_title("Growth per interval", fontsize=9, pad=8)
                ax.legend(fontsize=7, facecolor='#0e1014', edgecolor='#1f2535', labelcolor='#e2e6f0')
                plt.tight_layout()
                st.pyplot(fig, transparent=True)
                plt.close()

    with tt4:
        st.markdown("<div class='sec-head'><span class='sec-head-accent'>▦</span> Full data table</div>", unsafe_allow_html=True)
        rows = []
        for i, rm in enumerate(rich_metrics):
            prev = rich_metrics[i-1]['area'] if i > 0 else None
            rows.append({
                "Image":        i + 1,
                "File":         rm['filename'],
                "Severity":     rm['severity'],
                "Area (px²)":   rm['area'],
                "Δ Area":       rm['area'] - prev if prev is not None else 0,
                "Mean width":   round(rm.get('mean_width', 0), 2),
                "Max width":    round(rm.get('max_width', 0), 2),
                "Skel. length": rm['skeleton_length'],
                "Confidence":   f"{rm.get('confidence',0):.0f}%",
                "Risk score":   rm.get('risk_score', "—"),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, width="content", height=420, hide_index=True)

        c_dl1, c_dl2 = st.columns([1, 4])
        with c_dl1:
            if export_format == "CSV":
                st.download_button("⬇ Export CSV",
                    df.to_csv(index=False).encode(), "crack_data.csv", "text/csv")
            else:
                st.download_button("⬇ Export JSON",
                    df.to_json(orient='records').encode(), "crack_data.json", "application/json")