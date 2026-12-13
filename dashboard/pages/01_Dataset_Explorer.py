from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Dataset Explorer",
    page_icon="📊",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "final"


@st.cache_data
def load_data():
    return pd.read_pickle(
        DATA_DIR / "healthring_final_dataset.pkl"
    )


df = load_data()

df["Geometry"] = df["ring"].map({
    "ring1": "Reflective",
    "ring2": "Transmissive"
})

df["activity_display"] = (
    df["activity_display"].fillna("Unknown")
)

st.title("📊 Interactive Dataset Explorer")

st.write(
    "Explore physiological recordings across different "
    "studies, ring geometries, participants and activities."
)

st.caption("Source: Final selected HealthRing V2.1.1 dataset")

# -----------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------

st.sidebar.header("Dataset Filters")

studies = st.sidebar.multiselect(
    "Experimental Study",
    options=sorted(df["Experiment"].unique()),
    default=sorted(df["Experiment"].unique())
)

rings = st.sidebar.multiselect(
    "Ring Geometry",
    options=["Reflective", "Transmissive"],
    default=["Reflective", "Transmissive"]
)

filtered = df[
    df["Experiment"].isin(studies)
    & df["Geometry"].isin(rings)
].copy()

activity_options = sorted(
    filtered["activity_display"].unique()
)

activities = st.sidebar.multiselect(
    "Activity",
    options=activity_options,
    default=activity_options
)

filtered = filtered[
    filtered["activity_display"].isin(activities)
]

participant_options = sorted(
    filtered["participant_id"].astype(str).unique()
)

participant = st.sidebar.selectbox(
    "Participant",
    ["All Participants"] + participant_options
)

if participant != "All Participants":
    filtered = filtered[
        filtered["participant_id"].astype(str)
        == participant
    ]

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# -----------------------------------------
# DYNAMIC METRICS
# -----------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Recording Windows", f"{len(filtered):,}")

c2.metric(
    "Participants",
    filtered["participant_id"].nunique()
)

c3.metric(
    "Average Heart Rate",
    f"{filtered['hr'].mean():.2f} BPM"
    if filtered["hr"].notna().any() else "N/A"
)

c4.metric(
    "Average SpO₂",
    f"{filtered['spo2'].mean():.2f}%"
    if filtered["spo2"].notna().any() else "N/A"
)

st.divider()

# -----------------------------------------
# STUDY AND ACTIVITY DISTRIBUTION
# -----------------------------------------

st.header("Dataset Distribution")

left, right = st.columns(2)

with left:

    study_counts = (
        filtered["Experiment"]
        .value_counts()
        .rename_axis("Study")
        .reset_index(name="Windows")
    )

    fig = px.pie(
        study_counts,
        names="Study",
        values="Windows",
        hole=0.5,
        title="Study-wise Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

with right:

    activity_counts = (
        filtered["activity_display"]
        .value_counts()
        .rename_axis("Activity")
        .reset_index(name="Windows")
    )

    fig = px.bar(
        activity_counts,
        x="Activity",
        y="Windows",
        color="Activity",
        title="Activity-wise Distribution"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------
# UNIVARIATE ANALYSIS
# -----------------------------------------

st.divider()
st.header("Univariate Analysis")

parameters = {
    "Heart Rate (BPM)": "hr",
    "Respiratory Rate (breaths/min)": "resp_rr",
    "Oxygen Saturation (%)": "spo2",
    "Systolic Blood Pressure": "BP_sys",
    "Diastolic Blood Pressure": "BP_dia",
    "Sampling Frequency": "fs",
    "Acceleration RMS": "acc_rms"
}

parameter = st.selectbox(
    "Select a numerical variable",
    list(parameters.keys())
)

column = parameters[parameter]

valid = filtered.dropna(subset=[column])

if valid.empty:

    st.warning(
        "This measurement is unavailable for "
        "the selected recordings."
    )

else:

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            valid,
            x=column,
            color="Geometry",
            nbins=40,
            marginal="rug",
            title=f"Distribution of {parameter}",
            barmode="overlay",
            opacity=0.65
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.box(
            valid,
            x="Geometry",
            y=column,
            color="Geometry",
            title=f"Boxplot of {parameter}"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Descriptive Statistics")

    stats = valid[column].describe().to_frame()

    stats.loc["Skewness"] = valid[column].skew()
    stats.loc["Kurtosis"] = valid[column].kurt()

    st.dataframe(
        stats.round(4),
        use_container_width=True
    )

# -----------------------------------------
# BIVARIATE ANALYSIS
# -----------------------------------------

st.divider()
st.header("Bivariate Analysis")

numerical_columns = [
    "hr",
    "resp_rr",
    "spo2",
    "acc_rms",
    "relative_motion",
    "ir-quality",
    "red-quality",
    "ir_spectral_hr",
    "red_spectral_hr"
]

numerical_columns = [
    col for col in numerical_columns
    if col in filtered.columns
]

left, right = st.columns(2)

with left:
    x_axis = st.selectbox(
        "X-axis variable",
        numerical_columns,
        index=0
    )

with right:
    y_axis = st.selectbox(
        "Y-axis variable",
        numerical_columns,
        index=1
    )

scatter_data = filtered.dropna(
    subset=[x_axis, y_axis]
)

if scatter_data.empty:

    st.warning("No jointly available values.")

else:

    fig = px.scatter(
        scatter_data,
        x=x_axis,
        y=y_axis,
        color="Geometry",
        hover_data=["Experiment", "activity_display"],
        opacity=0.6,
        title=f"{x_axis} vs {y_axis}"
    )

    st.plotly_chart(fig, use_container_width=True)

    correlation = scatter_data[x_axis].corr(
        scatter_data[y_axis]
    )

    st.metric(
        "Pearson Correlation",
        f"{correlation:.4f}"
    )

# -----------------------------------------
# MULTIVARIATE ANALYSIS
# -----------------------------------------

st.divider()
st.header("Multivariate Analysis")

correlation_matrix = filtered[
    numerical_columns
].corr()

fig = px.imshow(
    correlation_matrix,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    aspect="auto",
    title="Correlation Heatmap"
)

fig.update_layout(height=550)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------
# MISSING VALUES
# -----------------------------------------

st.divider()
st.header("Missing Value Analysis")

target_columns = [
    "hr",
    "resp_rr",
    "spo2",
    "BP_sys",
    "BP_dia"
]

missing = pd.DataFrame({
    "Parameter": target_columns,
    "Missing": [
        filtered[col].isna().sum()
        for col in target_columns
    ],
    "Available": [
        filtered[col].notna().sum()
        for col in target_columns
    ]
})

missing["Missing Percentage"] = (
    missing["Missing"] / len(filtered) * 100
)

fig = px.bar(
    missing,
    x="Parameter",
    y=["Available", "Missing"],
    barmode="stack",
    title="Physiological Reference Availability",
    color_discrete_map={
        "Available": "#2DD4BF",
        "Missing": "#F59E0B"
    }
)

st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    missing.round(2),
    hide_index=True,
    use_container_width=True
)

st.info(
    "Missing reference measurements are not imputed. "
    "Some measurements were not collected in every study."
)

# -----------------------------------------
# DATA PREVIEW
# -----------------------------------------

st.divider()
st.header("Filtered Dataset Preview")

preview_columns = [
    "participant_id",
    "Experiment",
    "Geometry",
    "activity_display",
    "hr",
    "resp_rr",
    "spo2",
    "acc_rms"
]

st.dataframe(
    filtered[preview_columns].head(100),
    hide_index=True,
    use_container_width=True
)

st.caption(
    "Academic research prototype — "
    "not intended for clinical diagnosis."
)