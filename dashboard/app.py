from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="HealthRing Analytics",
    page_icon="💍",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "outputs" / "figures"

# Sidebar
with st.sidebar:
    st.title("💍 HealthRing")
    st.caption("Physiological Signal Analytics")

    st.divider()

    st.write("M.Tech Research Project")
    st.write("Data Visualization and Analysis")

    st.divider()

    st.caption("HealthRing Dataset V2.1.1")

# Main heading
st.title("HealthRing Analytics")

st.subheader(
    "Can a Transmissive Ring Teach a Reflective Ring?"
)

st.write(
    "An interactive research platform for wearable "
    "physiological signal analysis, motion artifact "
    "investigation and machine learning."
)

st.divider()

# Project statistics
c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Original Windows", "7,062")
c2.metric("Selected Windows", "5,938")
c3.metric("Participants", "50")
c4.metric("Synchronized Pairs", "1,687")
c5.metric("Extracted Features", "38")

st.divider()

# Dataset distribution
st.header("Dataset Overview")

study_data = pd.DataFrame({
    "Study": ["Health", "Daily", "Treadmill"],
    "Windows": [1980, 2495, 2587]
})

split_data = pd.DataFrame({
    "Cohort": [
        "Training",
        "Internal Testing",
        "External Treadmill"
    ],
    "Windows": [2724, 650, 2564],
    "Participants": [24, 6, 20]
})

left, right = st.columns(2)

with left:
    fig = px.pie(
        study_data,
        names="Study",
        values="Windows",
        hole=0.55,
        title="Original Dataset Distribution",
        color_discrete_sequence=[
            "#38BDF8",
            "#2DD4BF",
            "#A78BFA"
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with right:
    fig = px.bar(
        split_data,
        x="Cohort",
        y="Windows",
        color="Cohort",
        text="Windows",
        hover_data=["Participants"],
        title="Final Dataset Allocation"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# Research findings
st.divider()
st.header("Research Highlights")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Reflective HR MAE",
    "5.15 BPM"
)

c2.metric(
    "HR Feature Reduction",
    "76.32%"
)

c3.metric(
    "IR Quality Adjusted p-value",
    "0.01239"
)

st.info(
    "Both ring geometries showed decreasing median "
    "signal quality across increasing motion categories."
)

st.warning(
    "Knowledge distillation increased prediction "
    "error under the evaluated configuration."
)

# Existing research figures
st.divider()
st.header("Research Visualization Gallery")

images = sorted(FIGURE_DIR.glob("*.png"))

if images:

    selected = st.selectbox(
        "Select a research visualization",
        images,
        format_func=lambda p: p.stem.replace("_", " ").title()
    )

    st.image(
        str(selected),
        use_container_width=True
    )

else:
    st.warning("Research figures not found.")

st.divider()

st.caption(
    "Academic research prototype. "
    "Not intended for medical diagnosis."
)