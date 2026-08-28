import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import html
from pathlib import Path
import joblib
import torch
import torch.nn as nn

# Global chart theme: white canvas + blue/purple dashboard accents
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#dbe4f5",
    "axes.labelcolor": "#475467",
    "xtick.color": "#667085",
    "ytick.color": "#667085",
    "text.color": "#172554",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "font.size": 10,
})

st.set_page_config(page_title="Customer Lifetime Value Prediction & Customer Analytics System", page_icon="💰", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
/* ===== MODERN HR-STYLE CUSTOMER INTELLIGENCE UI ===== */
.stApp {
    background: #ffffff;
    color: #172554;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

/* Hide Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Top application bar */
.app-header {
    background: rgba(255,255,255,0.94);
    border: 1px solid #e8e7f7;
    border-radius: 18px;
    padding: 14px 20px;
    margin-bottom: 18px;
    box-shadow: 0 8px 28px rgba(39, 35, 100, 0.06);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-icon {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
    box-shadow: 0 7px 18px rgba(79,70,229,.25);
}

.brand-title {
    font-size: 19px;
    font-weight: 800;
    color: #111827;
    line-height: 1.1;
}

.brand-subtitle {
    font-size: 12px;
    color: #667085;
    margin-top: 3px;
}

.ready-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 9px 14px;
    border-radius: 999px;
    background: #ecfdf3;
    color: #087443;
    border: 1px solid #abefc6;
    font-size: 13px;
    font-weight: 700;
}

/* Hero */
.hero {
    background:
        radial-gradient(circle at 90% 15%, rgba(124,58,237,.11), transparent 28%),
        linear-gradient(135deg, #ffffff 0%, #f7f5ff 100%);
    border: 1px solid #e7e4fb;
    border-radius: 24px;
    padding: 28px 30px;
    margin-bottom: 20px;
    box-shadow: 0 12px 34px rgba(39, 35, 100, 0.07);
}

.eyebrow {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 999px;
    background: #f0edff;
    color: #4f46e5;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .05em;
    text-transform: uppercase;
}

.hero h1 {
    font-size: 34px;
    line-height: 1.12;
    margin: 14px 0 8px 0;
    color: #172554;
}

.hero h1 span {
    color: #5b35d5;
}

.hero p {
    color: #667085;
    font-size: 15px;
    max-width: 720px;
    line-height: 1.65;
}

/* Cards */
.card {
    background: #ffffff;
    border: 1px solid #e8e7f0;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 7px 22px rgba(16,24,40,.055);
    margin-bottom: 16px;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #e8e7f0;
    border-radius: 17px;
    padding: 16px 18px;
    min-height: 105px;
    box-shadow: 0 6px 18px rgba(16,24,40,.045);
}

.metric-label {
    color: #667085;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 7px;
}

.metric-value {
    color: #172554;
    font-size: 25px;
    font-weight: 850;
}

.metric-note {
    color: #12b76a;
    font-size: 11px;
    margin-top: 5px;
}

.section-title {
    font-size: 20px;
    font-weight: 800;
    color: #172554;
    margin: 22px 0 12px 0;
}

/* Risk panels */
.high-risk, .medium-risk, .low-risk {
    padding: 17px;
    border-radius: 15px;
    border: 1px solid transparent;
}

.high-risk {
    background: #fff1f0;
    border-color: #fecdca;
    border-left: 5px solid #d92d20;
}

.medium-risk {
    background: #fffaeb;
    border-color: #fedf89;
    border-left: 5px solid #f79009;
}

.low-risk {
    background: #ecfdf3;
    border-color: #abefc6;
    border-left: 5px solid #12b76a;
}

/* ================================
   NEW CUSTOMER PAGE - INPUT TEXT
   ================================ */

/* Input box */
.stTextInput input,
.stNumberInput input,
.stSelectbox input,
.stSelectbox div[data-baseweb="select"] > div {
    border-radius: 12px !important;
    border: 1px solid #d9d7ef !important;
    min-height: 44px !important;
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* Number input text */
.stNumberInput input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Text input */
.stTextInput input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Selectbox selected value */
.stSelectbox div[data-baseweb="select"] * {
    color: #000000 !important;
}

/* Labels */
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stSlider label,
[data-testid="stWidgetLabel"] p {
    color: #000000 !important;
    font-weight: 600 !important;
}

/* Slider value */
.stSlider [data-testid="stTickBar"],
.stSlider [data-testid="stThumbValue"] {
    color: #000000 !important;
}

/* Placeholder text */
.stTextInput input::placeholder,
.stNumberInput input::placeholder {
    color: #555555 !important;
    opacity: 1 !important;
}

/* Focus */
.stTextInput input:focus,
.stNumberInput input:focus {
    border-color: #7c3aed !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,.10) !important;
    color: #000000 !important;
}

/* Buttons */
.stButton > button {
    border-radius: 11px !important;
    border: 1px solid #dedbf5 !important;
    background: #ffffff !important;
    color: #3730a3 !important;
    font-weight: 700 !important;
    min-height: 42px;
    transition: all .15s ease;
}

.stButton > button:hover {
    border-color: #7c3aed !important;
    background: #f7f5ff !important;
    transform: translateY(-1px);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f4cce 0%, #2563eb 58%, #eaf2ff 100%);
    border-right: 1px solid #d6e4ff;
    box-shadow: 8px 0 28px rgba(37,99,235,.10);
}

[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.34));
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: rgba(255,255,255,.82) !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.24) !important;
}

[data-testid="stSidebar"] .stButton button {
    width: 100%;
    text-align: left;
    border: 1px solid rgba(255,255,255,.75) !important;
    background: rgba(255,255,255,.96) !important;
    color: #111827 !important;
    padding: 10px 13px;
    border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,.05);
}

[data-testid="stSidebar"] .stButton button:hover {
    background: #eff6ff !important;
    color: #111827 !important;
    border-color: #ffffff !important;
    transform: translateX(2px);
}

[data-testid="stSidebar"] .stButton button:focus {
    background: #dbeafe !important;
    color: #111827 !important;
    border-color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    border-color: rgba(255,255,255,.18) !important;
}

[data-testid="stSidebar"] .sidebar-model-card {
    background: rgba(255,255,255,.96);
    color: #17316d;
    border-radius: 16px;
    padding: 14px;
    margin: 8px 0;
    box-shadow: 0 10px 24px rgba(0,0,0,.10);
}

[data-testid="stSidebar"] .sidebar-model-card * {
    color: #17316d !important;
}


[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e8e7f0;
    border-radius: 16px;
    padding: 13px;
    box-shadow: 0 5px 17px rgba(16,24,40,.04);
}

[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

div[data-testid="stTabs"] button {
    font-weight: 700;
}


/* ===== GLASSMORPHIC ANALYTICS ===== */
.glass-card { background:linear-gradient(135deg,rgba(255,255,255,.92),rgba(245,248,255,.80)); border:1px solid rgba(99,102,241,.14); border-radius:22px; padding:18px 18px 12px 18px; box-shadow:0 14px 35px rgba(37,99,235,.08),inset 0 1px 0 rgba(255,255,255,.85); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px); margin-bottom:18px; }
.glass-title { color:#172554; font-size:16px; font-weight:800; margin-bottom:2px; }
.glass-subtitle { color:#667085; font-size:11px; margin-bottom:8px; }
.blue-accent { height:4px; width:46px; border-radius:99px; background:linear-gradient(90deg,#2563eb,#7c3aed); margin:6px 0 12px 0; }
[data-testid="stMetricValue"] { color:#172554 !important; }
[data-testid="stMetricLabel"] { color:#667085 !important; }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,#2563eb,#4f46e5) !important; color:#fff !important; border:none !important; box-shadow:0 8px 18px rgba(37,99,235,.20); }

/* Every chart gets the same soft glass surface */
[data-testid="stImage"] {
    background:linear-gradient(135deg,rgba(255,255,255,.94),rgba(247,250,255,.82));
    border:1px solid rgba(99,102,241,.12);
    border-radius:18px;
    padding:8px;
    box-shadow:0 10px 28px rgba(37,99,235,.07);
}
 .about-card { background:#fff; border:1px solid #dbeafe; border-radius:20px; padding:22px; box-shadow:0 10px 28px rgba(37,99,235,.07); margin-bottom:18px; }
.about-card .about-kicker { color:#2563eb; font-size:11px; font-weight:850; letter-spacing:.08em; text-transform:uppercase; margin-bottom:8px; }
.about-card h3 { margin:0 0 8px 0; color:#172554; }
.about-card p { margin:0; color:#667085; line-height:1.65; }
.workflow-step { background:linear-gradient(135deg,#fff,#f8fbff); border:1px solid #dbeafe; border-left:4px solid #2563eb; border-radius:16px; padding:16px; min-height:125px; box-shadow:0 7px 20px rgba(37,99,235,.06); }
.workflow-step .num { color:#2563eb; font-size:12px; font-weight:850; margin-bottom:6px; }
.workflow-step .title { color:#172554; font-weight:800; font-size:15px; margin-bottom:5px; }
.workflow-step .desc { color:#667085; font-size:12px; line-height:1.55; }
.team-card { background:#fff; border:1px solid #dbeafe; border-radius:18px; padding:18px; box-shadow:0 8px 24px rgba(37,99,235,.07); min-height:150px; margin-bottom:14px; }
.team-card .team-role { color:#2563eb; font-size:11px; font-weight:850; text-transform:uppercase; letter-spacing:.05em; }
.team-card .team-name { color:#172554; font-size:16px; font-weight:850; margin:5px 0; }
.team-card .team-detail { color:#667085; font-size:12px; line-height:1.55; }
.risk-summary { background:linear-gradient(135deg,#fff,#f8fbff); border:1px solid #dbeafe; border-radius:20px; padding:18px; box-shadow:0 10px 28px rgba(37,99,235,.07); margin-bottom:16px; }
.risk-number { color:#172554; font-size:27px; font-weight:900; }
.risk-label { color:#667085; font-size:11px; font-weight:700; margin-top:3px; }
.footer-note {
    text-align: center;
    color: #98a2b3;
    font-size: 11px;
    margin-top: 28px;
}

/* ===== FINAL SIDEBAR OVERRIDE ===== */
[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    width: 285px !important;
    min-width: 285px !important;
    transform: translateX(0) !important;
    background: linear-gradient(180deg, #0f4cce 0%, #2563eb 62%, #eaf2ff 100%) !important;
}

/* Sidebar navigation buttons */
[data-testid="stSidebar"] .stButton > button {
    background: #ffffff !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    border: 1px solid rgba(255,255,255,.95) !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] .stButton > button *,
[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stButton > button:focus {
    background: #dbeafe !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Sidebar title/team text */
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown div {
    color: #ffffff;
}

/* Remove the empty Streamlit sidebar toggle box */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    display: none !important;
    visibility: hidden !important;
}

/* ===== BLUE + WHITE LINE DECORATIVE BACKGROUND ===== */
.main .block-container {
    position: relative;
    background-color: #ffffff;
    overflow: hidden;
}

/* White flowing lines over the blue sidebar */
[data-testid="stSidebar"] {
    position: relative;
    overflow: hidden;
}

[data-testid="stSidebar"]::before {
    content: "";
    position: absolute;
    inset: -80px -120px -80px -80px;
    background:
        repeating-linear-gradient(
            125deg,
            transparent 0px,
            transparent 34px,
            rgba(255,255,255,.13) 35px,
            rgba(255,255,255,.13) 37px,
            transparent 38px,
            transparent 72px
        );
    pointer-events: none;
    z-index: 0;
}

[data-testid="stSidebar"]::after {
    content: "";
    position: absolute;
    width: 360px;
    height: 360px;
    right: -190px;
    bottom: -150px;
    border: 2px solid rgba(255,255,255,.16);
    border-radius: 50%;
    box-shadow:
        0 0 0 28px rgba(255,255,255,.08),
        0 0 0 58px rgba(255,255,255,.055),
        0 0 0 90px rgba(255,255,255,.035);
    pointer-events: none;
    z-index: 0;
}

/* Keep sidebar content above its decorative lines */
[data-testid="stSidebar"] > div:first-child {
    position: relative;
    z-index: 1;
}

/* ===== ATTRACTIVE BLUE LINE BACKGROUND FOR ALL PAGES ===== */
.main .block-container {
    position: relative;
    background:
        linear-gradient(135deg, rgba(255,255,255,.97), rgba(244,248,255,.94));
    border-radius: 24px;
}

/* Layer 1: clean diagonal blue line pattern */
.main .block-container::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
        repeating-linear-gradient(
            125deg,
            transparent 0px,
            transparent 42px,
            rgba(37,99,235,.075) 43px,
            rgba(37,99,235,.075) 45px,
            transparent 46px,
            transparent 88px
        ),
        repeating-linear-gradient(
            55deg,
            transparent 0px,
            transparent 95px,
            rgba(59,130,246,.035) 96px,
            rgba(59,130,246,.035) 98px,
            transparent 99px,
            transparent 190px
        );
    pointer-events: none;
    z-index: 0;
}

/* Layer 2: large flowing blue curves */
.main .block-container::after {
    content: "";
    position: fixed;
    width: 760px;
    height: 760px;
    right: -410px;
    top: 30px;
    border: 2px solid rgba(37,99,235,.13);
    border-radius: 50%;
    box-shadow:
        0 0 0 32px rgba(37,99,235,.075),
        0 0 0 66px rgba(37,99,235,.055),
        0 0 0 104px rgba(37,99,235,.038),
        0 0 0 146px rgba(37,99,235,.022);
    pointer-events: none;
    z-index: 0;
}

/* Extra blue wave lines at the lower-left of every page */
.main .block-container {
    background-image:
        radial-gradient(ellipse 420px 210px at -5% 108%, transparent 61%, rgba(37,99,235,.085) 61.5%, transparent 62.2%),
        radial-gradient(ellipse 520px 260px at -8% 110%, transparent 65%, rgba(37,99,235,.060) 65.5%, transparent 66.2%),
        radial-gradient(ellipse 620px 310px at -10% 112%, transparent 69%, rgba(37,99,235,.040) 69.5%, transparent 70.2%),
        linear-gradient(135deg, rgba(255,255,255,.97), rgba(244,248,255,.94));
    background-attachment: fixed;
}

/* Keep actual page content above decorative lines */
.main .block-container > * {
    position: relative;
    z-index: 1;
}

/* ===== RESPONSIVE NAVIGATION ===== */

/* Desktop/laptop: mobile dropdown is hidden */
.st-key-mobile_navigation_container {
    display: none !important;
}

@media screen and (max-width: 900px) {

    /* Tablet + mobile: hide sidebar completely */
    [data-testid="stSidebar"] {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        min-width: 0 !important;
    }

    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }

    /* Full-width content */
    .main .block-container {
        max-width: 100% !important;
        padding-left: 16px !important;
        padding-right: 16px !important;
        padding-top: 1rem !important;
    }

    /* Show mobile/tablet page dropdown */
    .st-key-mobile_navigation_container {
        display: block !important;
        background: #ffffff !important;
        border: 1px solid #dbeafe !important;
        border-radius: 15px !important;
        padding: 10px 12px 2px 12px !important;
        margin-bottom: 18px !important;
        box-shadow: 0 7px 22px rgba(37,99,235,.08) !important;
    }

    .st-key-mobile_navigation_container label {
        color: #2563eb !important;
        font-weight: 800 !important;
    }

    .st-key-mobile_navigation_container [data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 2px solid #bfdbfe !important;
        border-radius: 11px !important;
        color: #172554 !important;
    }

    .st-key-mobile_navigation_container [data-baseweb="select"] span {
        color: #172554 !important;
    }
}

@media screen and (max-width: 600px) {
    .main .block-container {
        padding-left: 11px !important;
        padding-right: 11px !important;
    }

    .st-key-mobile_navigation_container {
        margin-bottom: 13px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# DEPLOYMENT-SAFE PROJECT PATHS
# Works locally on Windows and on Streamlit Cloud/Linux.
# Repository structure:
# CLV-Analytics-systems/
# ├── Dashboard/app.py
# └── Data/...
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "Data"

DATA_PATH = DATA_DIR / "customer_persona_final.csv"

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"customer_persona_final.csv was not found. Expected: {DATA_PATH}"
    )


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    df = load_data()
except Exception as e:
    st.error("Could not load customer_persona_final.csv")
    st.write(str(e))
    st.stop()


required_columns = [
    "Customer_ID",
    "Predicted_CLV",
    "Churn_Probability"
]

missing_columns = [
    x for x in required_columns
    if x not in df.columns
]

if missing_columns:
    st.error("Required columns are missing.")
    st.write(missing_columns)
    st.stop()


if "Customer_ID" in df.columns:
    df["Customer_ID"] = df["Customer_ID"].astype(str)


total_customers = len(df)

average_clv = pd.to_numeric(
    df["Predicted_CLV"],
    errors="coerce"
).mean()

average_churn = pd.to_numeric(
    df["Churn_Probability"],
    errors="coerce"
).mean() * 100


if "CLV_Level" not in df.columns:

    q25 = df["Predicted_CLV"].quantile(0.25)
    q75 = df["Predicted_CLV"].quantile(0.75)

    df["CLV_Level"] = np.where(
        df["Predicted_CLV"] >= q75,
        "HIGH",
        np.where(
            df["Predicted_CLV"] >= q25,
            "MEDIUM",
            "LOW"
        )
    )


if "Churn_Risk" not in df.columns:

    df["Churn_Risk"] = np.where(
        df["Churn_Probability"] >= 0.58,
        "HIGH",
        np.where(
            df["Churn_Probability"] >= 0.40,
            "MEDIUM",
            "LOW"
        )
    )


if "Customer_Segment" not in df.columns:

    if "Total_Spending" in df.columns and "Total_Orders" in df.columns:

        spending_rank = df["Total_Spending"].rank(
            pct=True
        )

        orders_rank = df["Total_Orders"].rank(
            pct=True
        )

        score = (
            spending_rank +
            orders_rank
        ) / 2

        df["Customer_Segment"] = np.where(
            score >= 0.66,
            "High Value",
            np.where(
                score >= 0.33,
                "Medium Value",
                "Low Value"
            )
        )

    else:

        df["Customer_Segment"] = "Customer"


if "page" not in st.session_state:
    st.session_state.page = "Dashboard"


st.sidebar.markdown(
    """
    <div style="padding:8px 4px 18px 4px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:38px;height:38px;border-radius:12px;background:#ffffff;color:#2563eb;display:flex;align-items:center;justify-content:center;font-size:19px;box-shadow:0 7px 18px rgba(0,0,0,.12);">🧪</div>
            <div>
                <div style="font-size:18px;font-weight:850;color:#ffffff;">Customer Intelligence</div>
                <div style="font-size:11px;color:rgba(255,255,255,.78);margin-top:2px;">Analytics & retention workspace</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

pages = [
    ("🏠  Dashboard", "Dashboard"),
    ("👤  Customer Analysis", "Customer Analysis"),
    ("🦸 New Customers", "New Customers"),
    ("👥  Segmentation", "Segmentation"),
    ("📊  Data Analysis", "Data Analysis"),
    ("🤖  Model Performance", "Model Performance"),
    ("🚦  Risk Customers", "Risk Customers"),
    ("ℹ️  About Project", "About Project")
]

st.sidebar.markdown("**WORKSPACE**")
for button_text, page_name in pages:
    if st.sidebar.button(
        button_text,
        key="nav_" + page_name,
        use_container_width=True
    ):
        # Update both navigation states so the hidden mobile
        # dropdown cannot reset the page back to Dashboard.
        st.session_state.page = page_name
        st.session_state.mobile_page_navigation = page_name
        st.rerun()

st.sidebar.divider()
st.sidebar.markdown(
    """
    <div class="sidebar-model-card">
        <div style="font-size:11px;font-weight:850;letter-spacing:.08em;margin-bottom:10px;">FINAL MODELS</div>
        <div style="margin:7px 0;">💰 <b>CLV</b> · XGBoost</div>
        <div style="margin:7px 0;">🔴 <b>Churn</b> · ANN</div>
        <div style="margin:7px 0;">👥 <b>Segment</b> · K-Means</div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()
st.sidebar.markdown(
    """
    <div style="text-align:center;padding:10px 4px 4px 4px;">
        <div style="font-size:12px;color:rgba(255,255,255,.78);letter-spacing:.05em;">BUILT BY</div>
        <div style="font-size:20px;font-weight:900;color:#ffffff;margin-top:4px;">The AI Chemists 🧪</div>
        <div style="font-size:10px;color:rgba(255,255,255,.78);margin-top:3px;">Customer analytics workspace</div>
    </div>
    """,
    unsafe_allow_html=True
)

# =========================================================
# MOBILE / TABLET PAGE NAVIGATION
# Desktop/laptop uses the sidebar; tablet/mobile uses this dropdown.
# =========================================================

page_names = [page_name for _, page_name in pages]

# Initialize the mobile widget state once.
if "mobile_page_navigation" not in st.session_state:
    st.session_state.mobile_page_navigation = st.session_state.page

# Keep the stored mobile value valid.
if st.session_state.mobile_page_navigation not in page_names:
    st.session_state.mobile_page_navigation = st.session_state.page

with st.container(key="mobile_navigation_container"):
    mobile_page = st.selectbox(
        "📱 Page Navigation",
        options=page_names,
        key="mobile_page_navigation"
    )

# Only the mobile dropdown changes the page when its value differs.
if mobile_page != st.session_state.page:
    st.session_state.page = mobile_page
    st.rerun()

page = st.session_state.page


def page_title(title, subtitle):
    # Navbar removed. Keep only the page title/subtitle area.
    st.markdown(
        f"""
        <div style="margin:8px 0 18px 2px;">
            <div class="eyebrow">WORKFORCE-STYLE CUSTOMER ANALYTICS</div>
            <div style="font-size:30px;font-weight:850;color:#172554;margin-top:10px;">{title}</div>
            <div style="font-size:13px;color:#667085;margin-top:5px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def get_customer_explanation(customer):

    clv = float(customer["Predicted_CLV"])

    churn = float(
        customer["Churn_Probability"]
    ) * 100

    clv_level = str(
        customer.get("CLV_Level", "MEDIUM")
    )

    churn_risk = str(
        customer.get("Churn_Risk", "MEDIUM")
    )

    explanation = []

    explanation.append(
        f"This customer has a predicted lifetime value of "
        f"{clv:,.2f} rupees."
    )

    explanation.append(
        f"The predicted churn probability is "
        f"{churn:.1f} percent."
    )

    explanation.append(
        f"The customer is classified as a "
        f"{clv_level.lower()} value customer."
    )

    explanation.append(
        f"The churn risk level is "
        f"{churn_risk.lower()}."
    )

    if "Total_Spending" in customer.index:
        explanation.append(
            f"Total spending is "
            f"{float(customer['Total_Spending']):,.2f} rupees."
        )

    if "Total_Orders" in customer.index:
        explanation.append(
            f"Total orders are "
            f"{float(customer['Total_Orders']):,.0f}."
        )

    if "Recency_Days" in customer.index:
        explanation.append(
            f"Recency is "
            f"{float(customer['Recency_Days']):,.0f} days."
        )

    if clv_level.upper() == "HIGH" and churn_risk.upper() == "HIGH":

        explanation.append(
            "This is a high value customer who is also at high "
            "risk of leaving. Immediate retention action is recommended."
        )

    elif clv_level.upper() == "HIGH":

        explanation.append(
            "This customer has strong future value. Loyalty campaigns "
            "and premium product recommendations can be useful."
        )

    elif churn_risk.upper() == "HIGH":

        explanation.append(
            "The customer shows high churn risk. A personalized "
            "re-engagement campaign is recommended."
        )

    else:

        explanation.append(
            "The customer appears relatively stable. "
            "Regular engagement should be maintained."
        )

    return " ".join(explanation)


language_data = {

    "English": {
        "name": "English",
        "code": "en-US"
    }

}


def translation_text(text, language):

    if language == "English":
        return text

    translations = {

        "Hindi":
        "यह ग्राहक विश्लेषण प्रणाली ग्राहक के जीवनकाल मूल्य, "
        "चर्न संभावना और ग्राहक व्यवहार का विश्लेषण करती है। "
        "यह ग्राहक के मूल्य और जोखिम के आधार पर व्यापारिक कार्रवाई "
        "की सिफारिश करती है।",

        "Telugu":
        "ఈ కస్టమర్ విశ్లేషణ వ్యవస్థ కస్టమర్ జీవితకాల విలువ, "
        "చర్న్ అవకాశం మరియు కస్టమర్ ప్రవర్తనను విశ్లేషిస్తుంది. "
        "కస్టమర్ విలువ మరియు ప్రమాదం ఆధారంగా వ్యాపార చర్యలను "
        "సిఫారసు చేస్తుంది.",

        "Tamil":
        "இந்த வாடிக்கையாளர் பகுப்பாய்வு அமைப்பு வாடிக்கையாளர் "
        "வாழ்நாள் மதிப்பு, வாடிக்கையாளர் விலகல் வாய்ப்பு மற்றும் "
        "வாடிக்கையாளர் நடத்தையை பகுப்பாய்வு செய்கிறது.",

        "Kannada":
        "ಈ ಗ್ರಾಹಕ ವಿಶ್ಲೇಷಣಾ ವ್ಯವಸ್ಥೆಯು ಗ್ರಾಹಕರ ಜೀವನಕಾಲ ಮೌಲ್ಯ, "
        "ಚರ್ನ್ ಸಾಧ್ಯತೆ ಮತ್ತು ಗ್ರಾಹಕರ ನಡವಳಿಕೆಯನ್ನು ವಿಶ್ಲೇಷಿಸುತ್ತದೆ.",

        "Malayalam":
        "ഈ ഉപഭോക്തൃ വിശകലന സംവിധാനം ഉപഭോക്താവിന്റെ ജീവിതകാല മൂല്യം, "
        "ചേൺ സാധ്യത, ഉപഭോക്തൃ പെരുമാറ്റം എന്നിവ വിശകലനം ചെയ്യുന്നു."
    }

    if language in translations:
        return translations[language]

    return text


def speech_button(text, language, key):

    safe_text = html.escape(
        text.replace("'", "\\'")
    )

    lang_code = language_data[
        language
    ]["code"]

    script = f"""
    <script>
    function speakText_{key}() {{
        var text = '{safe_text}';
        var speech = new SpeechSynthesisUtterance(text);
        speech.lang = '{lang_code}';
        speech.rate = 0.9;
        speech.pitch = 1;
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(speech);
    }}
    </script>

    <button onclick="speakText_{key}()"
    style="
    padding:10px 18px;
    border-radius:10px;
    border:1px solid #d0d5dd;
    background:#ffffff;
    cursor:pointer;
    font-size:15px;
    ">
    🔊 Read Explanation
    </button>
    """

    st.components.v1.html(
        script,
        height=55
    )
# ============================================================
# NEW CUSTOMER PREDICTION MODELS
# ============================================================

# ============================================================
# DEPLOYMENT-SAFE MODEL FILE SEARCH
# ============================================================
def find_model_file(filename):
    candidates = [
        BASE_DIR / filename,
        BASE_DIR / "Data" / filename,
        BASE_DIR / "models" / filename,
        PROJECT_DIR / filename,
        PROJECT_DIR / "Data" / filename,
        PROJECT_DIR / "data" / filename,
        PROJECT_DIR / "models" / filename,
        PROJECT_DIR / "Models" / filename,
    ]

    for path in candidates:
        if path.is_file():
            return path.resolve()

    return None


class ChurnANN(nn.Module):

    def __init__(self, input_dim=24):
        super().__init__()

        self.layer1 = nn.Linear(input_dim, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 16)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = torch.relu(self.layer3(x))
        return self.output(x)


@st.cache_resource
def load_prediction_assets():

    assets = {}

    clv_path = find_model_file("clv_xgboost_model.pkl")
    scaler_path = find_model_file("churn_ann_scaler.pkl")
    features_path = find_model_file("churn_ann_features.pkl")
    threshold_path = find_model_file("churn_ann_threshold.pkl")
    churn_model_path = find_model_file("churn_ann_model.pth")

    required = {
        "CLV model": clv_path,
        "Churn scaler": scaler_path,
        "Churn features": features_path,
        "Churn threshold": threshold_path,
        "Churn ANN model": churn_model_path,
    }

    missing = [
        name for name, path in required.items()
        if path is None
    ]

    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
        )

    assets["clv_model"] = joblib.load(clv_path)

    assets["churn_scaler"] = joblib.load(
        scaler_path
    )

    assets["churn_features"] = joblib.load(
        features_path
    )

    assets["churn_threshold"] = float(
        joblib.load(threshold_path)
    )

    churn_model = ChurnANN(
        input_dim=len(assets["churn_features"])
    )

    state = torch.load(
        churn_model_path,
        map_location="cpu"
    )

    churn_model.load_state_dict(state)
    churn_model.eval()

    assets["churn_model"] = churn_model

    return assets


try:
    PREDICTION_ASSETS = load_prediction_assets()
    PREDICTION_ERROR = None
except Exception as e:
    PREDICTION_ASSETS = None
    PREDICTION_ERROR = f"{type(e).__name__}: {e}"


def build_new_customer_features(values):

    orders = max(
        float(values["Total_Orders"]),
        1.0
    )

    spending = max(
        float(values["Total_Spending"]),
        0.0
    )

    quantity = max(
        float(values["Total_Quantity"]),
        0.0
    )

    tenure = max(
        float(values["Customer_Tenure_Days"]),
        1.0
    )

    avg_days = max(
        float(values["Avg_Days_Between_Purchases"]),
        0.0
    )

    return {

        "Avg_Order_Value":
            float(values["Avg_Order_Value"]),

        "Avg_Unit_Price":
            float(values["Avg_Unit_Price"]),

        "Avg_Discount":
            float(values["Avg_Discount"]),

        "Return_Rate":
            float(values["Return_Rate"]),

        "Recency_Days":
            float(values["Recency_Days"]),

        "Customer_Tenure_Days":
            tenure,

        "Purchase_Frequency_Per_Month":
            float(values["Purchase_Frequency_Per_Month"]),

        "Category_Diversity":
            float(values["Category_Diversity"]),

        "Digital_Purchase_Ratio":
            float(values["Digital_Purchase_Ratio"]),

        "Preferred_Category":
            values["Preferred_Category"],

        "Preferred_Channel":
            values["Preferred_Channel"],

        "Purchase_Trend":
            float(values["Purchase_Trend"]),

        "Avg_Days_Between_Purchases":
            avg_days,

        "Spending_Per_Order":
            spending / orders,

        "Quantity_Per_Order":
            quantity / orders,

        "Spending_Per_Day":
            spending / tenure,

        "Orders_Per_Tenure_Day":
            orders / tenure,

        "Return_Orders_Ratio":
            float(values["Return_Count"]) / orders,

        "Early_Order_Ratio":
            float(values["Early_Orders"]) / orders,

        "Late_Order_Ratio":
            float(values["Late_Orders"]) / orders,

        "Purchase_Consistency":
            1.0 / (avg_days + 1.0),
    }


def build_churn_ann_input(values, features):

    row = pd.DataFrame(
        0.0,
        index=[0],
        columns=features
    )

    numeric_features = [

        "Total_Orders",
        "Total_Spending",
        "Total_Quantity",
        "Avg_Order_Value",
        "Avg_Unit_Price",
        "Avg_Discount",
        "Return_Count",
        "Return_Rate",
        "Recency_Days",
        "Customer_Tenure_Days",
        "Purchase_Frequency_Per_Month",
        "Category_Diversity",
        "Digital_Purchase_Ratio",
        "Early_Orders",
        "Late_Orders",
        "Purchase_Trend",
        "Avg_Days_Between_Purchases"

    ]

    for feature in numeric_features:

        if feature in row.columns:

            row.loc[0, feature] = float(
                values[feature]
            )

    category_col = (
        "Preferred_Category_"
        + str(values["Preferred_Category"])
    )

    channel_col = (
        "Preferred_Channel_"
        + str(values["Preferred_Channel"])
    )

    if category_col in row.columns:

        row.loc[0, category_col] = 1.0

    if channel_col in row.columns:

        row.loc[0, channel_col] = 1.0

    return row


def predict_new_customer(values):

    if PREDICTION_ASSETS is None:

        raise RuntimeError(
            "Prediction models could not be loaded. "
            "Check the Data folder."
        )

   

    engineered = build_new_customer_features(
        values
    )

    clv_row = pd.DataFrame(
        [engineered]
    )

    clv_prediction = float(
        PREDICTION_ASSETS["clv_model"].predict(
            clv_row
        )[0]
    )

    clv_prediction = max(
        0.0,
        clv_prediction
    )

   

    churn_row = build_churn_ann_input(
        values,
        PREDICTION_ASSETS["churn_features"]
    )

    churn_scaled = (
        PREDICTION_ASSETS["churn_scaler"]
        .transform(churn_row)
    )

    churn_tensor = torch.tensor(
        churn_scaled,
        dtype=torch.float32
    )

    with torch.no_grad():

        churn_logit = float(
            PREDICTION_ASSETS["churn_model"](
                churn_tensor
            ).item()
        )

    churn_probability = float(
        1.0 / (
            1.0 +
            np.exp(
                -np.clip(
                    churn_logit,
                    -60,
                    60
                )
            )
        )
    )

    churn_threshold = (
        PREDICTION_ASSETS[
            "churn_threshold"
        ]
    )

  

    if churn_probability >= churn_threshold:

        churn_risk = "HIGH"

    elif churn_probability >= 0.40:

        churn_risk = "MEDIUM"

    else:

        churn_risk = "LOW"

    return (
        clv_prediction,
        churn_probability,
        churn_risk
    )



def style_chart(fig, ax):
    fig.patch.set_alpha(0)
    ax.set_facecolor("#ffffff")
    ax.grid(axis="y", alpha=0.10, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#dbe4f5")
    ax.spines["bottom"].set_color("#dbe4f5")
    ax.tick_params(colors="#667085", labelsize=9)
    ax.xaxis.label.set_color("#475467")
    ax.yaxis.label.set_color("#475467")
    ax.title.set_color("#172554")
    ax.title.set_fontweight("bold")

def glass_chart_header(title, subtitle=""):
    sub = "<div class=\"glass-subtitle\">" + subtitle + "</div>" if subtitle else ""
    st.markdown(
        "<div class=\"glass-card\"><div class=\"glass-title\">" + title + "</div><div class=\"blue-accent\"></div>" + sub,
        unsafe_allow_html=True
    )

def glass_chart_footer():
    st.markdown("</div>", unsafe_allow_html=True)

if page == "Dashboard":

    page_title(
        "💰 Customer Lifetime Value Prediction & Customer Analytics System",
        "Customer Lifetime Value • Churn Prediction • Segmentation • Business Intelligence"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "💰 Average CLV",
        f"₹{average_clv:,.0f}"
    )

    col3.metric(
        "🔴 Average Churn",
        f"{average_churn:.2f}%"
    )

    col4.metric(
        "📊 Features",
        f"{len(df.columns)}"
    )

    st.markdown(
        '<div class="section-title">📊 Customer Analytics</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        glass_chart_header("💰 CLV Distribution", "Predicted customer lifetime value across the customer base")
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="none")
        ax.hist(pd.to_numeric(df["Predicted_CLV"], errors="coerce").dropna(), bins=25, color="#2563eb", alpha=0.82, edgecolor="#ffffff", linewidth=1.0)
        ax.set_xlabel("Predicted CLV")
        ax.set_ylabel("Customers")
        ax.set_title("Customer Lifetime Value Distribution", fontsize=12, pad=10)
        style_chart(fig, ax)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    with col2:

        glass_chart_header("🚦 Churn Risk Distribution", "Low, medium and high-risk customers")
        risk_order = ["LOW", "MEDIUM", "HIGH"]
        risk_counts = df["Churn_Risk"].astype(str).str.upper().value_counts()
        risk_values = [int(risk_counts.get(level, 0)) for level in risk_order]
        risk_colors = ["#22c55e", "#f59e0b", "#ef4444"]
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="none")
        bars = ax.bar(risk_order, risk_values, color=risk_colors, alpha=0.88, width=0.58)
        ax.set_title("Customers by Churn Risk", fontsize=12, pad=10)
        ax.set_xlabel("Risk Level")
        ax.set_ylabel("Customers")
        style_chart(fig, ax)
        for bar, value in zip(bars, risk_values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{value:,}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#172554")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    st.markdown('<div class="section-title">💎 Customer Value Levels</div>', unsafe_allow_html=True)
    value_order = ["LOW", "MEDIUM", "HIGH"]
    value_counts = df["CLV_Level"].astype(str).str.upper().value_counts()
    value_values = [int(value_counts.get(level, 0)) for level in value_order]
    value_colors = ["#ef4444", "#f59e0b", "#2563eb"]
    glass_chart_header("Customer Value Mix", "Distribution of customers by predicted lifetime value")
    fig, ax = plt.subplots(figsize=(11, 3.7), facecolor="none")
    bars = ax.barh(value_order, value_values, color=value_colors, alpha=0.88, height=0.52)
    ax.invert_yaxis()
    ax.set_xlabel("Customers")
    ax.set_title("Low / Medium / High Customer Value", fontsize=12, pad=10)
    style_chart(fig, ax)
    ax.grid(axis="x", alpha=0.10); ax.grid(axis="y", visible=False)
    for bar, value in zip(bars, value_values):
        ax.text(bar.get_width(), bar.get_y()+bar.get_height()/2, f"  {value:,}", va="center", fontsize=10, fontweight="bold", color="#172554")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    glass_chart_footer()

    st.markdown(
        '<div class="section-title">🎯 Business Insights</div>',
        unsafe_allow_html=True
    )

    high_clv_count = len(
        df[
            df["Predicted_CLV"]
            >= df["Predicted_CLV"].quantile(0.75)
        ]
    )

    high_churn_count = len(
        df[
            df["Churn_Probability"] >= 0.58
        ]
    )

    total_value = df[
        "Predicted_CLV"
    ].sum()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.info(
            f"💎 **High Value Customers**\n\n"
            f"{high_clv_count:,} customers are in "
            f"the top 25% of predicted CLV."
        )

    with col2:

        st.warning(
            f"🚨 **Potential Churn Customers**\n\n"
            f"{high_churn_count:,} customers have "
            f"churn probability ≥ 0.58."
        )

    with col3:

        st.success(
            f"💰 **Predicted Customer Value**\n\n"
            f"₹{total_value:,.0f}"
        )
elif page == "New Customers":

    page_title(
        "🆕 New Customers",
        "Predict CLV and churn risk for a brand-new customer"
    )

    st.markdown(
        """
        <div class="about-card">
            <div class="about-kicker">AI CUSTOMER PREDICTION</div>
            <h3>🆕 Predict a New Customer</h3>
            <p>
                Enter the customer's purchase and behaviour details.
                The trained <b>XGBoost</b> model predicts 6-month CLV
                and the trained <b>ANN</b> predicts churn probability.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Show the real deployment problem instead of silently failing.
    if PREDICTION_ASSETS is None:
        st.error("❌ Prediction models could not be loaded on this server.")
        st.code(PREDICTION_ERROR or "Unknown model loading error")
        st.info(
            "Expected model files: clv_xgboost_model.pkl, "
            "churn_ann_scaler.pkl, churn_ann_features.pkl, "
            "churn_ann_threshold.pkl and churn_ann_model.pth"
        )
        st.caption(f"App folder: {BASE_DIR}")
        st.caption(f"Data folder: {DATA_DIR}")

    c1, c2, c3 = st.columns(3)

    with c1:
        total_orders = st.number_input(
            "Total Orders", min_value=0, value=10, step=1
        )

        total_spending = st.number_input(
            "Total Spending (₹)",
            min_value=0.0,
            value=25000.0,
            step=500.0
        )

        total_quantity = st.number_input(
            "Total Quantity", min_value=0, value=25, step=1
        )

        avg_unit_price = st.number_input(
            "Average Unit Price (₹)",
            min_value=0.0,
            value=1000.0,
            step=50.0
        )

        avg_discount = st.number_input(
            "Average Discount (%)",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=1.0
        )

        return_count = st.number_input(
            "Return Count", min_value=0, value=1, step=1
        )

    with c2:
        recency_days = st.number_input(
            "Recency (days)",
            min_value=0.0,
            value=30.0,
            step=1.0
        )

        tenure_days = st.number_input(
            "Customer Tenure (days)",
            min_value=1.0,
            value=180.0,
            step=1.0
        )

        category_diversity = st.slider(
            "Category Diversity",
            min_value=1,
            max_value=5,
            value=3
        )

        preferred_category = st.selectbox(
            "Preferred Category",
            ["Electronics", "Fashion", "Grocery", "Home", "Sports"]
        )

        preferred_channel = st.selectbox(
            "Preferred Channel",
            ["Online", "Store"]
        )

        digital_ratio = st.slider(
            "Digital Purchase Ratio",
            0.0,
            1.0,
            0.6,
            0.01
        )

    with c3:
        early_orders = st.number_input(
            "Early Orders",
            min_value=0,
            value=5,
            step=1
        )

        late_orders = st.number_input(
            "Late Orders",
            min_value=0,
            value=5,
            step=1
        )

        purchase_trend = st.number_input(
            "Purchase Trend",
            min_value=0.0,
            value=1.0,
            step=0.01
        )

        avg_days_between = st.number_input(
            "Average Days Between Purchases",
            min_value=0.0,
            value=30.0,
            step=1.0
        )

        purchase_consistency = st.number_input(
            "Purchase Consistency",
            min_value=0.0,
            value=0.02,
            step=0.001,
            format="%.3f"
        )

    # -----------------------------
    # Derived features
    # -----------------------------

    orders = float(total_orders)
    spending = float(total_spending)
    quantity = float(total_quantity)
    returns = float(return_count)
    tenure = max(float(tenure_days), 1.0)

    avg_order_value = spending / orders if orders > 0 else 0.0
    return_rate = returns / orders if orders > 0 else 0.0

    purchase_frequency = (
        orders / (tenure / 30.0)
        if tenure > 0
        else 0.0
    )

    quantity_per_order = (
        quantity / orders
        if orders > 0
        else 0.0
    )

    spending_per_day = spending / tenure

    orders_per_tenure_day = orders / tenure

    return_orders_ratio = (
        returns / orders
        if orders > 0
        else 0.0
    )

    total_early_late = max(
        early_orders + late_orders,
        1
    )

    early_ratio = early_orders / total_early_late
    late_ratio = late_orders / total_early_late

    new_customer = {

        "Total_Orders": orders,

        "Total_Spending": spending,

        "Total_Quantity": quantity,

        "Avg_Order_Value": avg_order_value,

        "Avg_Unit_Price": float(avg_unit_price),

        "Avg_Discount": float(avg_discount),

        "Return_Count": returns,

        "Return_Rate": return_rate,

        "Recency_Days": float(recency_days),

        "Customer_Tenure_Days": tenure,

        "Purchase_Frequency_Per_Month": purchase_frequency,

        "Category_Diversity": float(category_diversity),

        "Digital_Purchase_Ratio": float(digital_ratio),

        "Preferred_Category": preferred_category,

        "Preferred_Channel": preferred_channel,

        "Early_Orders": float(early_orders),

        "Late_Orders": float(late_orders),

        "Purchase_Trend": float(purchase_trend),

        "Avg_Days_Between_Purchases": float(avg_days_between),

        "Spending_Per_Order": avg_order_value,

        "Quantity_Per_Order": quantity_per_order,

        "Spending_Per_Day": spending_per_day,

        "Orders_Per_Tenure_Day": orders_per_tenure_day,

        "Return_Orders_Ratio": return_orders_ratio,

        "Early_Order_Ratio": early_ratio,

        "Late_Order_Ratio": late_ratio,

        "Purchase_Consistency": float(
            purchase_consistency
        )
    }

    # -----------------------------
    # Prediction
    # -----------------------------

    if st.button(
        "🚀 Predict CLV & Churn",
        type="primary",
        use_container_width=True
    ):

        try:

            predicted_clv, churn_probability, churn_risk = \
                predict_new_customer(new_customer)

            q25 = float(
                pd.to_numeric(
                    df["Predicted_CLV"],
                    errors="coerce"
                ).quantile(0.25)
            )

            q75 = float(
                pd.to_numeric(
                    df["Predicted_CLV"],
                    errors="coerce"
                ).quantile(0.75)
            )

            if predicted_clv >= q75:
                clv_level = "HIGH"
            elif predicted_clv >= q25:
                clv_level = "MEDIUM"
            else:
                clv_level = "LOW"

            st.markdown(
                '<div class="section-title">🎯 Prediction Results</div>',
                unsafe_allow_html=True
            )

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "💰 Predicted 6-Month CLV",
                f"₹{predicted_clv:,.0f}"
            )

            r2.metric(
                "🔴 Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

            r3.metric(
                "🏷️ Customer Value",
                clv_level
            )

            # Churn result

            if churn_risk == "HIGH":

                st.error(
                    f"🚨 HIGH CHURN RISK\n\n"
                    f"Predicted churn probability: "
                    f"{churn_probability * 100:.2f}%"
                )

                action = (
                    "Offer a retention incentive, "
                    "follow up quickly and address "
                    "recent inactivity."
                )

            elif churn_risk == "MEDIUM":

                st.warning(
                    f"⚠️ MEDIUM CHURN RISK\n\n"
                    f"Predicted churn probability: "
                    f"{churn_probability * 100:.2f}%"
                )

                action = (
                    "Use personalized recommendations, "
                    "reminders and targeted offers."
                )

            else:

                st.success(
                    f"🟢 LOW CHURN RISK\n\n"
                    f"Predicted churn probability: "
                    f"{churn_probability * 100:.2f}%"
                )

                action = (
                    "Build loyalty with rewards, "
                    "cross-sell and up-sell opportunities."
                )

            st.markdown(
                '<div class="section-title">💡 Recommended Action</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""<div class="about-card"><div class="about-kicker">BUSINESS ACTION</div><h3>🎯 {action}</h3><p>Our AI system predicts the customer's future value using XGBoost and evaluates churn risk using an Artificial Neural Network (ANN).</p></div>""",
                unsafe_allow_html=True
            )

        except Exception as e:

            st.error("❌ Prediction failed.")
            st.exception(e)
            st.caption(
                "The full error above is shown so deployment issues such as "
                "missing dependencies, incompatible model versions, or feature "
                "mismatches can be identified directly."
            )


elif page == "Customer Analysis":

    page_title(
        "👤 Customer Analysis",
        "Analyze individual customer value, churn risk and behaviour"
    )

    customer_id = st.selectbox(
        "🔎 Select Customer ID",
        options=df["Customer_ID"].tolist(),
        index=0,
        help="Choose a customer to view CLV, churn risk, behaviour and recommended actions."
    )

    customer = df[
        df["Customer_ID"] == customer_id
    ].iloc[0]

    predicted_clv = float(
        customer["Predicted_CLV"]
    )

    churn_probability = float(
        customer["Churn_Probability"]
    )

    churn_percentage = (
        churn_probability * 100
    )

    clv_level = str(
        customer["CLV_Level"]
    )

    churn_risk = str(
        customer["Churn_Risk"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customer ID",
        customer_id
    )

    col2.metric(
        "💰 Predicted CLV",
        f"₹{predicted_clv:,.2f}"
    )

    col3.metric(
        "🔴 Churn Probability",
        f"{churn_percentage:.2f}%"
    )

    col4.metric(
        "CLV Level",
        clv_level
    )

    st.markdown(
        '<div class="section-title">🚦 Customer Status</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if clv_level.upper() == "HIGH":

            st.markdown(
                """
                <div class="low-risk">
                <b>💎 HIGH VALUE CUSTOMER</b>
                <br><br>
                This customer has strong predicted future value.
                </div>
                """,
                unsafe_allow_html=True
            )

        elif clv_level.upper() == "MEDIUM":

            st.markdown(
                """
                <div class="medium-risk">
                <b>🟡 MEDIUM VALUE CUSTOMER</b>
                <br><br>
                This customer has moderate predicted value.
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="high-risk">
                <b>🔴 LOW VALUE CUSTOMER</b>
                <br><br>
                This customer has relatively low predicted value.
                </div>
                """,
                unsafe_allow_html=True
            )

    with col2:

        if churn_risk.upper() == "HIGH":

            st.markdown(
                """
                <div class="high-risk">
                <b>🚨 HIGH CHURN RISK</b>
                <br><br>
                Immediate retention action is recommended.
                </div>
                """,
                unsafe_allow_html=True
            )

        elif churn_risk.upper() == "MEDIUM":

            st.markdown(
                """
                <div class="medium-risk">
                <b>⚠️ MEDIUM CHURN RISK</b>
                <br><br>
                Customer behaviour should be monitored.
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="low-risk">
                <b>🟢 LOW CHURN RISK</b>
                <br><br>
                Customer currently appears stable.
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">📌 Customer Behaviour</div>',
        unsafe_allow_html=True
    )

    possible_features = [
        "Total_Spending",
        "Total_Orders",
        "Avg_Order_Value",
        "Avg_Unit_Price",
        "Recency_Days",
        "Avg_Days_Between_Purchases",
        "Purchase_Frequency_Per_Month",
        "Purchase_Trend",
        "Customer_Tenure_Days",
        "Return_Rate",
        "Avg_Discount",
        "Category_Diversity"
    ]

    available_features = [
        x for x in possible_features
        if x in df.columns
    ]

    if available_features:

        feature_cols = st.columns(4)

        for i, feature in enumerate(
            available_features
        ):

            value = customer[feature]

            try:

                value = float(value)

                if any(
                    word in feature
                    for word in [
                        "Spending",
                        "Value",
                        "Price"
                    ]
                ):

                    display_value = f"₹{value:,.2f}"

                else:

                    display_value = f"{value:,.2f}"

            except:

                display_value = str(value)

            feature_cols[
                i % 4
            ].metric(
                feature.replace("_", " "),
                display_value
            )

    st.markdown(
        '<div class="section-title">🎯 Customer Persona</div>',
        unsafe_allow_html=True
    )

    if (
        clv_level.upper() == "HIGH"
        and
        churn_risk.upper() == "HIGH"
    ):

        persona = "💎 VIP Customer At Risk"

    elif clv_level.upper() == "HIGH":

        persona = "⭐ Loyal High-Value Customer"

    elif churn_risk.upper() == "HIGH":

        persona = "⚠️ At-Risk Customer"

    else:

        persona = "👤 Regular Customer"

    st.success(persona)

    st.markdown(
        '<div class="section-title">💡 Recommended Action</div>',
        unsafe_allow_html=True
    )

    if (
        clv_level.upper() == "HIGH"
        and
        churn_risk.upper() == "HIGH"
    ):

        st.error(
            "🚨 Immediate VIP retention campaign recommended."
        )

        st.write("🎁 Provide personalized incentives.")
        st.write("📞 Prioritize customer engagement.")
        st.write("💎 Protect high future customer value.")

    elif clv_level.upper() == "HIGH":

        st.success(
            "⭐ Focus on loyalty and repeat purchases."
        )

        st.write("🎁 Offer loyalty benefits.")
        st.write("🛍️ Recommend premium products.")

    elif churn_risk.upper() == "HIGH":

        st.warning(
            "⚠️ Launch a personalized re-engagement campaign."
        )

        st.write("📩 Send personalized communication.")
        st.write("🎁 Consider a targeted offer.")
        st.write("📈 Monitor future behaviour.")

    else:

        st.info(
            "🟢 Maintain engagement and monitor behaviour."
        )

    st.markdown(
        '<div class="section-title">🧠 Customer Explanation</div>',
        unsafe_allow_html=True
    )

    explanation = get_customer_explanation(
        customer
    )

    language = st.selectbox(
        "🌐 Select Explanation Language",
        list(language_data.keys()),
        key="language_select"
    )

    translated_explanation = translation_text(
        explanation,
        language
    )

    st.info(
        translated_explanation
    )

    speech_button(
        translated_explanation,
        language,
        "customer"
    )

    st.markdown(
        '<div class="section-title">💰 CLV Prediction Explanation</div>',
        unsafe_allow_html=True
    )

    explanation_features = [
        "Total_Spending",
        "Total_Orders",
        "Avg_Order_Value",
        "Avg_Unit_Price",
        "Recency_Days",
        "Avg_Days_Between_Purchases",
        "Purchase_Frequency_Per_Month",
        "Purchase_Trend"
    ]

    available = [
        x for x in explanation_features
        if x in df.columns
    ]

    if available:

        impacts = []

        for feature in available:

            current_value = pd.to_numeric(
                customer[feature],
                errors="coerce"
            )

            mean_value = pd.to_numeric(
                df[feature],
                errors="coerce"
            ).mean()

            if pd.isna(current_value):
                current_value = 0

            if pd.isna(mean_value):
                mean_value = 0

            impacts.append(
                current_value - mean_value
            )

        shap_like_df = pd.DataFrame({
            "Feature": available,
            "Impact": impacts
        })

        shap_like_df["Absolute"] = (
            shap_like_df["Impact"].abs()
        )

        shap_like_df = shap_like_df.sort_values(
            "Absolute",
            ascending=False
        ).head(8)

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        values = shap_like_df["Impact"].values
        names = shap_like_df["Feature"].values

        positive = values >= 0
        negative = values < 0

        ax.barh(
            names[positive],
            values[positive],
            label="Higher than average"
        )

        ax.barh(
            names[negative],
            values[negative],
            label="Lower than average"
        )

        ax.axvline(
            0,
            linewidth=1
        )

        ax.set_title(
            "Customer Feature Impact on CLV"
        )

        ax.set_xlabel(
            "Difference from Customer Average"
        )

        ax.legend()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "This dashboard explanation is based on the customer's "
            "feature values compared with the dataset average. "
            "It is not claiming to be a true SHAP calculation."
        )

    else:

        st.warning(
            "No suitable customer behaviour features were found."
        )

    st.markdown(
        '<div class="section-title">🔴 Churn Prediction Explanation</div>',
        unsafe_allow_html=True
    )

    churn_features = [
        "Recency_Days",
        "Total_Orders",
        "Total_Spending",
        "Avg_Order_Value",
        "Purchase_Frequency_Per_Month",
        "Purchase_Trend",
        "Avg_Days_Between_Purchases"
    ]

    churn_available = [
        x for x in churn_features
        if x in df.columns
    ]

    if churn_available:

        churn_impacts = []

        for feature in churn_available:

            current_value = pd.to_numeric(
                customer[feature],
                errors="coerce"
            )

            mean_value = pd.to_numeric(
                df[feature],
                errors="coerce"
            ).mean()

            if pd.isna(current_value):
                current_value = 0

            if pd.isna(mean_value):
                mean_value = 0

            churn_impacts.append(
                current_value - mean_value
            )

        churn_explanation = pd.DataFrame({
            "Feature": churn_available,
            "Impact": churn_impacts
        })

        churn_explanation["Absolute"] = (
            churn_explanation["Impact"].abs()
        )

        churn_explanation = churn_explanation.sort_values(
            "Absolute",
            ascending=False
        ).head(7)

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        values = churn_explanation["Impact"].values
        names = churn_explanation["Feature"].values

        ax.barh(
            names,
            values
        )

        ax.axvline(
            0,
            linewidth=1
        )

        ax.set_title(
            "Customer Behaviour and Churn Indicators"
        )

        ax.set_xlabel(
            "Difference from Dataset Average"
        )

        st.pyplot(fig)

        plt.close(fig)

        churn_text = (
            f"This customer has a churn probability of "
            f"{churn_percentage:.1f} percent. "
            f"The selected ANN threshold is 0.58. "
            f"The current customer risk level is {churn_risk.lower()}."
        )

        st.info(churn_text)

        speech_button(
            churn_text,
            language,
            "churn"
        )

    else:

        st.warning(
            "Churn explanation features are not available."
        )


elif page == "Segmentation":

    page_title(
        "👥 Customer Segmentation",
        "Behaviour-based customer grouping using K-Means"
    )

    segment_counts = df["Customer_Segment"].value_counts()

    # Stable colors by segment name
    segment_colors = []
    for segment in segment_counts.index:
        name = str(segment).lower()
        if "high" in name:
            segment_colors.append("#2563eb")
        elif "medium" in name:
            segment_colors.append("#60a5fa")
        else:
            segment_colors.append("#bfdbfe")

    col1, col2 = st.columns(2)

    with col1:
        glass_chart_header(
            "👥 Customer Segment Share",
            "Distribution of customers across behavioural value groups"
        )

        fig, ax = plt.subplots(figsize=(7, 5))
        wedges, texts, autotexts = ax.pie(
            segment_counts.values,
            labels=segment_counts.index.astype(str),
            autopct="%1.1f%%",
            startangle=90,
            colors=segment_colors,
            wedgeprops={"linewidth": 3, "edgecolor": "#ffffff"},
            textprops={"color": "#172554", "fontweight": "bold", "fontsize": 9}
        )
        for autotext in autotexts:
            autotext.set_color("#172554")
            autotext.set_fontweight("bold")
        style_chart(fig, ax)
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    with col2:
        glass_chart_header(
            "📊 Customers by Segment",
            "Quick comparison of customer population by segment"
        )

        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(
            segment_counts.index.astype(str),
            segment_counts.values,
            color=segment_colors,
            edgecolor="#ffffff",
            linewidth=2,
            width=0.62
        )
        for bar, value in zip(bars, segment_counts.values):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height(),
                f"{int(value):,}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#172554"
            )
        style_chart(fig, ax)
        ax.set_title("")
        ax.set_xlabel("Customer Segment")
        ax.set_ylabel("Customers")
        plt.xticks(rotation=12)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    st.markdown('<div class="section-title">📋 Segment Intelligence</div>', unsafe_allow_html=True)

    summary = df.groupby("Customer_Segment").agg(
        Customers=("Customer_ID", "count"),
        Average_CLV=("Predicted_CLV", "mean"),
        Average_Churn=("Churn_Probability", "mean")
    )
    summary["Average_Churn"] *= 100
    summary.columns = ["Customers", "Average CLV", "Average Churn %"]

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(
        summary.round(2),
        use_container_width=True,
        hide_index=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Segment CLV comparison
    if "Predicted_CLV" in df.columns:
        glass_chart_header(
            "💎 Average CLV by Segment",
            "Higher-value segments should receive stronger loyalty and retention attention"
        )

        clv_segment = (
            df.groupby("Customer_Segment")["Predicted_CLV"]
            .mean()
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(10, 4.5))
        seg_colors = []
        for segment in clv_segment.index:
            name = str(segment).lower()
            seg_colors.append("#2563eb" if "high" in name else "#60a5fa" if "medium" in name else "#bfdbfe")

        bars = ax.barh(
            clv_segment.index.astype(str),
            clv_segment.values,
            color=seg_colors,
            edgecolor="#ffffff",
            linewidth=2
        )
        ax.invert_yaxis()
        for bar, value in zip(bars, clv_segment.values):
            ax.text(
                value,
                bar.get_y() + bar.get_height()/2,
                f"  ₹{value:,.0f}",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="#172554"
            )
        style_chart(fig, ax)
        ax.set_xlabel("Average Predicted CLV")
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()


elif page == "Data Analysis":

    page_title(
        "📊 Customer Data Analysis",
        "Explore important customer behaviour patterns"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", f"{df.shape[1]:,}")
    col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
    col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

    st.markdown('<div class="section-title">📋 Customer Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(df.head(100), use_container_width=True, height=360)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">📈 Customer Behaviour Analytics</div>', unsafe_allow_html=True)

    comparison_sets = [
        ("💰 Spending vs Orders", ["Total_Spending", "Total_Orders"]),
        ("🛒 Order Value vs Unit Price", ["Avg_Order_Value", "Avg_Unit_Price"]),
        ("📅 Recency vs Purchase Frequency", ["Recency_Days", "Purchase_Frequency_Per_Month"]),
        ("💎 CLV vs Churn", ["Predicted_CLV", "Churn_Probability"])
    ]

    for title, columns in comparison_sets:

        available = [x for x in columns if x in df.columns]

        if len(available) == 2:
            c1, c2 = st.columns(2)

            with c1:
                glass_chart_header(title, "Customer-level relationship")
                x = pd.to_numeric(df[available[0]], errors="coerce")
                y = pd.to_numeric(df[available[1]], errors="coerce")
                valid = x.notna() & y.notna()

                fig, ax = plt.subplots(figsize=(7, 4.2))
                ax.scatter(
                    x[valid],
                    y[valid],
                    s=30,
                    alpha=0.45,
                    color="#2563eb",
                    edgecolors="white",
                    linewidths=0.5
                )
                style_chart(fig, ax)
                ax.set_xlabel(available[0].replace("_", " "))
                ax.set_ylabel(available[1].replace("_", " "))
                ax.set_title("")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                glass_chart_footer()

            with c2:
                glass_chart_header(
                    "📦 Value Comparison",
                    f"Distribution of {available[0].replace('_', ' ')} and {available[1].replace('_', ' ')}"
                )

                # Convert to clean finite NumPy arrays before plotting.
                # This avoids Matplotlib boxplot issues caused by pandas
                # Series, NaN and infinite values.
                values_a = pd.to_numeric(
                    df[available[0]], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)

                values_b = pd.to_numeric(
                    df[available[1]], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)

                if len(values_a) > 0 and len(values_b) > 0:
                    fig, ax = plt.subplots(figsize=(7, 4.2))

                    bp = ax.boxplot(
                        [values_a, values_b],
                        tick_labels=[
                            available[0].replace("_", " "),
                            available[1].replace("_", " ")
                        ],
                        patch_artist=True,
                        widths=0.48,
                        boxprops={
                            "facecolor": "#dbeafe",
                            "edgecolor": "#2563eb",
                            "linewidth": 1.5
                        },
                        medianprops={
                            "color": "#7c3aed",
                            "linewidth": 2
                        },
                        whiskerprops={
                            "color": "#2563eb"
                        },
                        capprops={
                            "color": "#2563eb"
                        },
                        flierprops={
                            "marker": "o",
                            "markerfacecolor": "#60a5fa",
                            "markeredgecolor": "#2563eb",
                            "markersize": 4,
                            "alpha": 0.5
                        }
                    )

                    style_chart(fig, ax)
                    ax.set_title("")
                    ax.set_ylabel("Value")
                    ax.tick_params(axis="x", labelrotation=12)

                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    glass_chart_footer()
                else:
                    st.info(
                        "Not enough numeric data is available to display this "
                        "box plot."
                    )

    st.markdown('<div class="section-title">🔗 Feature Correlation</div>', unsafe_allow_html=True)

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) >= 2:
        correlation = numeric_df.corr()

        glass_chart_header(
            "🧠 Customer Feature Correlation",
            "Blue intensity shows the strength and direction of relationships between numeric features"
        )

        fig, ax = plt.subplots(figsize=(13, 8))
        image = ax.imshow(
            correlation,
            cmap="Blues",
            vmin=-1,
            vmax=1,
            aspect="auto"
        )
        ax.set_xticks(range(len(correlation.columns)))
        ax.set_yticks(range(len(correlation.columns)))
        ax.set_xticklabels(correlation.columns, rotation=90, fontsize=8)
        ax.set_yticklabels(correlation.columns, fontsize=8)
        ax.set_title("")
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Correlation")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

elif page == "Model Performance":

    page_title(
        "🤖 Model Performance",
        "Compare trained models and understand why the final models were selected"
    )

    # CLV model cards
    st.markdown('<div class="section-title">💰 CLV Prediction Models</div>', unsafe_allow_html=True)

    clv_results = pd.DataFrame({
        "Model": ["XGBoost", "ANN"],
        "R² Score": ["99.84%", "99.75%"],
        "MAE": ["₹2,743.70", "₹3,623.57"],
        "RMSE": ["₹3,669.90", "₹4,586.47"]
    })

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(clv_results, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        glass_chart_header(
            "📈 CLV R² Comparison",
            "Higher R² indicates stronger predictive fit"
        )
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        models = ["XGBoost", "ANN"]
        values = [99.84, 99.75]
        bars = ax.bar(models, values, color=["#2563eb", "#93c5fd"], edgecolor="#ffffff", linewidth=2, width=.52)
        ax.set_ylim(98, 100)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+.02, f"{value:.2f}%", ha="center", fontweight="bold", color="#172554")
        style_chart(fig, ax)
        ax.set_ylabel("R² Score (%)")
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    with c2:
        glass_chart_header(
            "💰 CLV Error Comparison",
            "Lower MAE is better"
        )
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        mae_values = [2743.70, 3623.57]
        bars = ax.bar(models, mae_values, color=["#2563eb", "#bfdbfe"], edgecolor="#ffffff", linewidth=2, width=.52)
        for bar, value in zip(bars, mae_values):
            ax.text(bar.get_x()+bar.get_width()/2, value+80, f"₹{value:,.0f}", ha="center", fontweight="bold", color="#172554")
        style_chart(fig, ax)
        ax.set_ylabel("MAE (₹)")
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    st.success("🏆 Final CLV Model → XGBoost")

    st.markdown('<div class="section-title">🔴 Churn Prediction Models</div>', unsafe_allow_html=True)

    churn_results = pd.DataFrame({
        "Model": ["ANN", "Random Forest"],
        "Accuracy": ["80.80%", "88.90%"],
        "Precision": ["26.67%", "38.00%"],
        "Recall": ["68.97%", "43.68%"],
        "F1 Score": ["38.46%", "40.64%"],
        "ROC-AUC": ["82.83%", "82.37%"]
    })

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(churn_results, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    glass_chart_header(
        "📊 Churn Model Comparison",
        "ANN is the selected model because recall is prioritized for catching more customers likely to churn"
    )

    fig, ax = plt.subplots(figsize=(11, 4.8))
    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    ann_values = [80.80, 26.67, 68.97, 38.46, 82.83]
    rf_values = [88.90, 38.00, 43.68, 40.64, 82.37]

    x = np.arange(len(metric_names))
    width = 0.34

    bars1 = ax.bar(x - width/2, ann_values, width, label="ANN", color="#2563eb", edgecolor="white")
    bars2 = ax.bar(x + width/2, rf_values, width, label="Random Forest", color="#bfdbfe", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.legend(frameon=False)

    for bars in [bars1, bars2]:
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x()+bar.get_width()/2,
                value+1.2,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#172554"
            )

    style_chart(fig, ax)
    ax.set_title("")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    glass_chart_footer()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            '<div class="glass-card"><div class="glass-title">🎯 ANN Recall</div>'
            '<div style="font-size:30px;font-weight:850;color:#2563eb;">68.97%</div>'
            '<div class="glass-subtitle">Better at identifying actual churn customers</div></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            '<div class="glass-card"><div class="glass-title">⚙️ Threshold</div>'
            '<div style="font-size:30px;font-weight:850;color:#7c3aed;">0.58</div>'
            '<div class="glass-subtitle">Optimized ANN decision threshold</div></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            '<div class="glass-card"><div class="glass-title">🏆 Final Churn Model</div>'
            '<div style="font-size:30px;font-weight:850;color:#2563eb;">ANN</div>'
            '<div class="glass-subtitle">Selected for higher recall</div></div>',
            unsafe_allow_html=True
        )

    st.info(
        "ANN was selected because it identifies more actual churn customers, "
        "with 68.97% recall, while maintaining 80.80% accuracy."
    )

    st.markdown('<div class="section-title">🏆 Final System Architecture</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="glass-title">💰 CLV</div>
                <div style="font-size:25px;font-weight:850;color:#2563eb;">XGBoost</div>
                <p>Customer Lifetime Value prediction</p>
                <b>R² = 99.84%</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="glass-title">🔴 Churn</div>
                <div style="font-size:25px;font-weight:850;color:#2563eb;">ANN</div>
                <p>Early churn identification</p>
                <b>Accuracy = 80.80%</b><br>
                <b>Recall = 68.97%</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="glass-card">
                <div class="glass-title">👥 Segmentation</div>
                <div style="font-size:25px;font-weight:850;color:#2563eb;">K-Means</div>
                <p>Behaviour-based customer grouping</p>
                <b>Customer intelligence</b>
            </div>
            """,
            unsafe_allow_html=True
        )


elif page == "Risk Customers":

    page_title(
        "🚦 Risk Customers",
        "Explore customers by churn risk and understand the value at stake"
    )

    risk_view = st.selectbox(
        "🔎 Customer Risk Filter",
        ["All Customers", "Risk Customers", "Non-Risk Customers"],
        key="risk_customer_filter"
    )

    risk_df = df.copy()
    risk_series = risk_df["Churn_Risk"].astype(str).str.upper().str.strip()

    if risk_view == "Risk Customers":
        risk_df = risk_df[risk_series.isin(["HIGH", "MEDIUM"])]
    elif risk_view == "Non-Risk Customers":
        risk_df = risk_df[risk_series == "LOW"]

    total_view = len(risk_df)
    total_view_clv = pd.to_numeric(risk_df["Predicted_CLV"], errors="coerce").sum()
    avg_view_clv = pd.to_numeric(risk_df["Predicted_CLV"], errors="coerce").mean()
    avg_view_churn = pd.to_numeric(risk_df["Churn_Probability"], errors="coerce").mean() * 100

    high_count = int((risk_series == "HIGH").sum())
    medium_count = int((risk_series == "MEDIUM").sum())
    low_count = int((risk_series == "LOW").sum())
    at_risk_df = df[risk_series.isin(["HIGH", "MEDIUM"])]
    at_risk_clv = pd.to_numeric(at_risk_df["Predicted_CLV"], errors="coerce").sum()

    c1, c2, c3, c4 = st.columns(4)
    for col, value, label in [
        (c1, f"{total_view:,}", "CUSTOMERS IN VIEW"),
        (c2, f"₹{total_view_clv:,.0f}", "TOTAL CLV IN VIEW"),
        (c3, f"₹{avg_view_clv:,.0f}", "AVERAGE CLV"),
        (c4, f"{avg_view_churn:.1f}%", "AVERAGE CHURN PROBABILITY")
    ]:
        with col:
            st.markdown(f'<div class="risk-summary"><div class="risk-number">{value}</div><div class="risk-label">{label}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🎯 Risk Overview</div>', unsafe_allow_html=True)
    oc1, oc2 = st.columns(2)

    with oc1:
        glass_chart_header("🚨 Risk Level Distribution", "High and medium customers represent the retention opportunity")
        labels = ["High Risk", "Medium Risk", "Low Risk"]
        vals = [high_count, medium_count, low_count]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.bar(labels, vals, color=["#ef4444", "#f59e0b", "#22c55e"], edgecolor="white", linewidth=2, width=.62)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, value, f"{value:,}", ha="center", va="bottom", fontweight="bold", color="#172554")
        style_chart(fig, ax)
        ax.set_ylabel("Customers")
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    with oc2:
        glass_chart_header("💰 CLV at Risk", "Predicted customer value associated with high and medium churn risk")
        not_risk_clv = pd.to_numeric(df.loc[risk_series == "LOW", "Predicted_CLV"], errors="coerce").sum()
        labels2 = ["CLV at Risk", "CLV not at Risk"]
        vals2 = [at_risk_clv, not_risk_clv]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.bar(labels2, vals2, color=["#ef4444", "#2563eb"], edgecolor="white", linewidth=2, width=.52)
        for bar, value in zip(bars, vals2):
            ax.text(bar.get_x()+bar.get_width()/2, value, f"₹{value:,.0f}", ha="center", va="bottom", fontweight="bold", color="#172554")
        style_chart(fig, ax)
        ax.set_ylabel("Predicted CLV (₹)")
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        glass_chart_footer()

    st.markdown('<div class="section-title">📋 Customer List</div>', unsafe_allow_html=True)
    display_cols = ["Customer_ID", "Predicted_CLV", "CLV_Level", "Churn_Probability", "Churn_Risk", "Customer_Segment"]
    display_cols = [c for c in display_cols if c in risk_df.columns]
    table = risk_df[display_cols].copy()
    if "Predicted_CLV" in table.columns:
        table["Predicted_CLV"] = pd.to_numeric(table["Predicted_CLV"], errors="coerce").round(2)
    if "Churn_Probability" in table.columns:
        table["Churn_Probability"] = (pd.to_numeric(table["Churn_Probability"], errors="coerce") * 100).round(2)
    table = table.rename(columns={"Customer_ID":"Customer ID", "Predicted_CLV":"Predicted CLV", "CLV_Level":"CLV Level", "Churn_Probability":"Churn Probability %", "Churn_Risk":"Churn Risk", "Customer_Segment":"Customer Segment"})
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(table, use_container_width=True, hide_index=True, height=430)
    st.markdown('</div>', unsafe_allow_html=True)

    if risk_view == "Risk Customers":
        st.warning(f"🚨 {total_view:,} customers are classified as HIGH or MEDIUM risk, representing ₹{total_view_clv:,.0f} in predicted CLV.")
    elif risk_view == "Non-Risk Customers":
        st.success(f"🟢 {total_view:,} customers are classified as LOW risk, representing ₹{total_view_clv:,.0f} in predicted CLV.")
    else:
        st.info(f"📊 Showing all {total_view:,} customers. Total predicted CLV: ₹{total_view_clv:,.0f}.")


elif page == "About Project":

    page_title("ℹ️ About Project", "Customer Lifetime Value Prediction & Customer Analytics System")

    st.markdown("""<div class="about-card"><div class="about-kicker">Customer Intelligence Platform</div><h3>Customer Lifetime Value Prediction & Customer Analytics System</h3><p>Machine learning and deep learning are used to predict customer value, identify churn risk, segment customers by behaviour and convert predictions into practical business actions.</p></div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👥 Customers", f"{total_customers:,}")
    col2.metric("📊 Dataset Features", f"{len(df.columns):,}")
    col3.metric("💰 Average CLV", f"₹{average_clv:,.0f}")
    col4.metric("🔴 Average Churn", f"{average_churn:.2f}%")

    st.markdown('<div class="section-title">🧠 Models Trained</div>', unsafe_allow_html=True)
    model_data = pd.DataFrame({"Problem":["Customer Lifetime Value","Customer Lifetime Value","Churn Prediction","Churn Prediction","Customer Segmentation"],"Models Trained":["XGBoost","ANN","ANN","Random Forest","K-Means"],"Purpose":["Predict future customer value","Predict future customer value","Identify customers likely to churn","Identify customers likely to churn","Group similar customers"]})
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(model_data, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🏆 Final Model Selection</div>', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    with a: st.markdown('<div class="about-card"><div class="about-kicker">CLV</div><h3>💰 XGBoost</h3><p><b>R² = 99.84%</b><br>Best performing CLV model.</p></div>', unsafe_allow_html=True)
    with b: st.markdown('<div class="about-card"><div class="about-kicker">Churn</div><h3>🔴 ANN</h3><p><b>Accuracy = 80.80%</b><br><b>Recall = 68.97%</b><br>Threshold = 0.58</p></div>', unsafe_allow_html=True)
    with c: st.markdown('<div class="about-card"><div class="about-kicker">Segmentation</div><h3>👥 K-Means</h3><p><b>Behaviour-based grouping</b><br>Creates actionable customer segments.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">📈 Final Results</div>', unsafe_allow_html=True)
    r1,r2 = st.columns(2)
    with r1:
        clv_about = pd.DataFrame({"Model":["XGBoost","ANN"],"R²":["99.84%","99.75%"],"MAE":["₹2,743.70","₹3,623.57"],"RMSE":["₹3,669.90","₹4,586.47"]})
        st.markdown('<div class="glass-card"><div class="glass-title">💰 CLV Model Results</div><div class="blue-accent"></div>', unsafe_allow_html=True)
        st.dataframe(clv_about, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with r2:
        churn_about = pd.DataFrame({"Metric":["Accuracy","Precision","Recall","F1 Score","ROC-AUC","Optimized Threshold"],"ANN Result":["80.80%","26.67%","68.97%","38.46%","82.83%","0.58"]})
        st.markdown('<div class="glass-card"><div class="glass-title">🔴 Churn Model Results</div><div class="blue-accent"></div>', unsafe_allow_html=True)
        st.dataframe(churn_about, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔄 Project Workflow</div>', unsafe_allow_html=True)
    workflow=[("01","Customer Data","Historical transaction and behavioural data."),("02","Feature Engineering","Recency, spending, orders, frequency and trends."),("03","CLV Prediction","XGBoost predicts future Customer Lifetime Value."),("04","Churn Prediction","ANN identifies customers who may leave."),("05","Customer Segmentation","K-Means groups customers based on behaviour."),("06","Customer Analytics","Predictions become personas, risk levels and actions.")]
    for row in [workflow[:3], workflow[3:]]:
        cols=st.columns(3)
        for col,(num,title,desc) in zip(cols,row):
            with col: st.markdown(f'<div class="workflow-step"><div class="num">STEP {num}</div><div class="title">{title}</div><div class="desc">{desc}</div></div>', unsafe_allow_html=True)
        st.write("")

    st.markdown('<div class="section-title">💡 Main Objective</div>', unsafe_allow_html=True)
    st.markdown('<div class="about-card"><div class="about-kicker">Business Goal</div><h3>From prediction to decision</h3><p>The main goal is not only to predict customers, but to convert model outputs into useful retention, loyalty and customer-value decisions.</p><div style="margin-top:14px;padding:12px 14px;border-radius:12px;background:#eff6ff;color:#1d4ed8;font-weight:750;">🎯 Predict → Understand → Prioritize → Act</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🚀 What This System Provides</div>', unsafe_allow_html=True)
    capabilities=["Customer Lifetime Value prediction","Churn risk identification","Customer segmentation","Individual customer analysis","Customer personas","Business recommendations","Multilingual customer explanation","Read-aloud explanation","Interactive analytics dashboard"]
    icons=["💰","🚨","👥","👤","🎯","💡","🌐","🔊","📊"]
    cols=st.columns(3)
    for i,(icon,text) in enumerate(zip(icons,capabilities)):
        with cols[i%3]: st.markdown(f'<div class="about-card" style="min-height:92px;padding:16px;"><div style="font-size:22px;">{icon}</div><div style="color:#172554;font-weight:800;margin-top:6px;">{text}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🧪 The AI Chemists — Team</div>', unsafe_allow_html=True)
    team=[("SHAIK ASIF RAHMAN","Team Lead","Data Collection · CLV Prediction using ML & DL","25KN1A61A0"),("NAIDU BARNABAS","Team Member","Data Preprocessing","25KN1A42CO"),("G. JYOTHIRMAYEE","Team Member","Churn Prediction using ML & DL","25KN1A05ET"),("GAJJELA MEGHANA","Team Member","Customer Analysis","25KN1A4440"),("SAYYED ASIF","Team Member","Project Deployment","25KN1A42EO")]
    for row in [team[:3],team[3:]]:
        cols=st.columns(3)
        for col,(name,role,work,roll) in zip(cols,row):
            with col: st.markdown(f'<div class="team-card"><div class="team-role">{role}</div><div class="team-name">{name}</div><div class="team-detail">{work}<br><b>Roll No:</b> {roll}</div></div>', unsafe_allow_html=True)
        st.write("")

# Minimal application footer
st.markdown(
    '<div class="footer-note">🔒 Customer data is used only for analytics & prediction · <b>Built by The AI Chemists 🧪</b></div>',
    unsafe_allow_html=True
)