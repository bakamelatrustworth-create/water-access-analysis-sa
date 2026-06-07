import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import base64
from pathlib import Path

from src.model import train_model

# -----------------------
# CONFIG
# -----------------------
st.set_page_config(
    page_title="Water Infrastructure Dashboard",
    page_icon="💧",
    layout="wide"
)

# -----------------------
# BACKGROUND
# -----------------------
def set_background(image_path):
    path = Path(image_path)

    if not path.exists():
        st.warning(f" Background image not found: {image_path}")
        return

    encoded = base64.b64encode(path.read_bytes()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .block-container {{
            background-color: rgba(255,255,255,0.95);
            padding: 2rem;
            border-radius: 15px;
        }}

        section[data-testid="stSidebar"] {{
            background-color: rgba(0,0,0,0.9);
        }}

        section[data-testid="stSidebar"] * {{
            color: white !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("static/images/bg.jpg")

st.markdown("### 👨‍💻 Developed by Trust | Data Science Dashboard")

# =======================
#  ADDED GLOBAL HEADER
# =======================
st.title("💧 Water Infrastructure Intelligence Dashboard")
st.markdown("### Real-time insights into water projects, budgets, and service delivery")

# -----------------------
# LOAD DATA (CSV ONLY)
# -----------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/processed/cleaned_data.csv")
        st.success(" Data loaded successfully")

    except FileNotFoundError:
        st.error(" CSV file not found. Check path: data/processed/cleaned_data.csv")
        return pd.DataFrame()

    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

    # -----------------------
    # CLEANING
    # -----------------------
    if 'amount' in df.columns:
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        df = df.dropna(subset=['amount'])
        df['amount'] = df['amount'].abs()

    return df


df = load_data()

# =======================
#  ADDED QUICK KPI BAR
# =======================
if not df.empty and 'amount' in df.columns:
    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Total Records", len(df))
    k2.metric("Total Budget", f"R {df['amount'].sum():,.0f}")
    k3.metric("Average Budget", f"R {df['amount'].mean():,.0f}")
    k4.metric("Max Budget", f"R {df['amount'].max():,.0f}")

# -----------------------
# SIDEBAR
# -----------------------
page = st.sidebar.radio("Navigation", [
    "Home",
    "Overview",
    "Analysis",
    "Municipality",
    "Model",
    "Data"
])

st.sidebar.title("Filters")

if not df.empty:

    if 'province' in df.columns:
        province = st.sidebar.selectbox(
            "Province",
            ["All"] + sorted(df['province'].dropna().unique())
        )
        if province != "All":
            df = df[df['province'] == province]

    if 'municipality' in df.columns:
        municipality = st.sidebar.selectbox(
            "Municipality",
            ["All"] + sorted(df['municipality'].dropna().unique())
        )
        if municipality != "All":
            df = df[df['municipality'] == municipality]

# =======================
# HOME
# =======================
if page == "Home":

    st.markdown("""
        <h1 style='text-align: center; font-size: 60px; color: #1f77b4;'>
        National Water Infrastructure Dashboard
        </h1>
    """, unsafe_allow_html=True)

    st.markdown("""
        <h4 style='text-align: center; color: gray;'>
        Monitoring Water Access, Budget Allocation & Service Delivery
        </h4>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Projects", len(df))

    if 'amount' in df.columns and not df.empty:
        col2.metric("Total Budget", f"R {df['amount'].sum():,.0f}")
        col3.metric("Avg Budget", f"R {df['amount'].mean():,.0f}")

    st.success("Use the sidebar to explore insights")

    #  ADDED INFO CARDS
    st.subheader("📌 What this dashboard shows")
    st.info("✔ Budget allocation across provinces")
    st.info("✔ Municipality-level project insights")
    st.info("✔ Data-driven infrastructure analysis")

# =======================
# OVERVIEW
# =======================
if page == "Overview":

    st.subheader("Budget Distribution")

    if 'amount' in df.columns:
        fig, ax = plt.subplots()
        df['amount'].hist(ax=ax, bins=30)
        ax.set_title("Budget Distribution")
        st.pyplot(fig)

        #  ADDED BOXPLOT
        st.subheader("Budget Spread")
        st.plotly_chart(px.box(df, y="amount", title="Budget Variability"))

# =======================
# ANALYSIS
# =======================
if page == "Analysis":

    st.subheader("National Analysis")

    if 'province' in df.columns:
        prov = df.groupby("province")["amount"].sum().reset_index()

        st.plotly_chart(
            px.bar(prov, x="province", y="amount", color="amount",
                   title="Budget by Province"),
            use_container_width=True
        )

        st.plotly_chart(
            px.pie(prov, names="province", values="amount",
                   title="Province Share"),
            use_container_width=True
        )

    if 'municipality' in df.columns:
        muni = df.groupby("municipality")["amount"].sum().nlargest(10).reset_index()

        st.plotly_chart(
            px.bar(muni, x="amount", y="municipality",
                   orientation="h"),
            use_container_width=True
        )

    # MAP
    if 'latitude' in df.columns and 'longitude' in df.columns:
        st.subheader("Project Locations")
        st.map(df[['latitude', 'longitude']].dropna())

# =======================
# MUNICIPALITY
# =======================
if page == "Municipality":

    st.subheader("Top Projects")

    if 'amount' in df.columns:
        st.dataframe(
            df.sort_values(by='amount', ascending=False).head(10),
            use_container_width=True
        )

# =======================
# MODEL
# =======================
if page == "Model":

    st.subheader("Model Performance")

    if not df.empty:
        model, score = train_model(df)

        if score:
            st.success(f"R² Score: {score:.2f}")
        else:
            st.warning("Not enough data")
    else:
        st.warning("No data available")

# =======================
# DATA
# =======================
if page == "Data":

    st.subheader("Dataset")

    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download CSV",
        df.to_csv(index=False),
        "data.csv"
    )

# =======================
# INSIGHTS
# =======================
if not df.empty and 'province' in df.columns:

    top = df.groupby("province")["amount"].sum().idxmax()
    st.success(f"✔ {top} has the highest investment")

    #  ADDED EXTRA INSIGHTS
    lowest = df.groupby("province")["amount"].sum().idxmin()
    st.warning(f"⚠ {lowest} has the lowest investment")

    st.info(" Insight: Investment distribution is uneven across provinces")

# =======================
# FOOTER
# =======================
st.markdown("---")
st.markdown("© 2026 Water Infrastructure Dashboard | Built with Streamlit 🚀")