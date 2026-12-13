from pathlib import Path
import json

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Feature Analysis",
    page_icon="📈",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "final"
FIGURE_DIR = ROOT / "outputs" / "figures"


# =========================================
# DATA LOADING
# =========================================

@st.cache_data
def load_data():
    return pd.read_pickle(
        DATA_DIR / "healthring_final_dataset.pkl"
    )


df = load_data()


# =========================================
# FEATURE DEFINITIONS
# =========================================

ppg_features = [
    "mean",
    "std",
    "rms",
    "range",
    "iqr",
    "skewness",
    "kurtosis",
    "ac_dc_ratio",
    "dominant_freq",
    "spectral_concentration",
    "peak_count",
    "peak_hr",
    "resp_freq",
    "spectral_hr",
    "spectral_rr"
]

ir_features = [
    f"ir_{f}" for f in ppg_features
]

red_features = [
    f"red_{f}" for f in ppg_features
]

motion_features = [
    "acc_mean",
    "acc_std",
    "acc_rms",
    "acc_energy",
    "acc_jerk_rms",
    "acc_dominant_freq"
]

optical_features = [
    "red_ir_correlation",
    "ratio_of_ratios"
]

all_features = (
    ir_features
    + red_features
    + motion_features
    + optical_features
)

all_features = [
    f for f in all_features
    if f in df.columns
]

removed_features = [
    "ir_rms",
    "ir_dominant_freq",
    "ir_resp_freq",
    "red_mean",
    "red_std",
    "red_rms",
    "red_range",
    "red_ac_dc_ratio",
    "red_dominant_freq",
    "red_resp_freq",
    "acc_mean"
]

candidate_features = [
    f for f in all_features
    if f not in removed_features
]


# =========================================
# HEADER
# =========================================

st.title("📈 Feature Engineering and PCA")

st.write(
    "Explore physiological feature distributions, "
    "redundancy, feature selection and dimensionality "
    "reduction."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Extracted Features", len(all_features))

c2.metric(
    "Correlation Filtered",
    len(candidate_features)
)

c3.metric("Selected HR Features", 9)

c4.metric("PCA Components (95%)", 16)

tabs = st.tabs([
    "Feature Overview",
    "Feature Distributions",
    "Correlation Analysis",
    "Feature Selection",
    "PCA Laboratory"
])


# =========================================
# TAB 1 — FEATURE OVERVIEW
# =========================================

with tabs[0]:

    st.header("Extracted Feature Categories")

    categories = pd.DataFrame({
        "Category": [
            "Infrared PPG",
            "Red PPG",
            "Accelerometer",
            "Optical Relationship"
        ],
        "Features": [15, 15, 6, 2]
    })

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            categories,
            names="Category",
            values="Features",
            hole=0.5,
            title="Feature Composition"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.markdown("### Feature Extraction")

        st.write(
            "Each recording contains thousands of "
            "raw physiological signal samples."
        )

        st.write(
            "These signals are represented using "
            "38 meaningful numerical features."
        )

        st.success(
            "All 5,938 selected recordings were "
            "successfully processed."
        )

    st.subheader("Feature Statistics")

    summary = df[all_features].describe().T

    summary["Missing"] = (
        df[all_features].isna().sum()
    )

    summary["Skewness"] = (
        df[all_features].skew()
    )

    st.dataframe(
        summary.round(4),
        use_container_width=True
    )


# =========================================
# TAB 2 — FEATURE DISTRIBUTIONS
# =========================================

with tabs[1]:

    st.header("Interactive Feature Distribution")

    feature = st.selectbox(
        "Select Extracted Feature",
        all_features
    )

    grouping = st.selectbox(
        "Compare By",
        [
            "ring",
            "Experiment",
            "activity_display",
            "split"
        ]
    )

    studies = st.multiselect(
        "Select Experimental Studies",
        sorted(df["Experiment"].unique()),
        default=sorted(
            df["Experiment"].unique()
        ),
        key="feature_studies"
    )

    filtered = df[
        df["Experiment"].isin(studies)
    ].dropna(subset=[feature])

    if filtered.empty:

        st.warning("No matching recordings.")

    else:

        left, right = st.columns(2)

        with left:

            fig = px.histogram(
                filtered,
                x=feature,
                color=grouping,
                nbins=50,
                opacity=0.65,
                barmode="overlay",
                title="Feature Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.box(
                filtered,
                x=grouping,
                y=feature,
                color=grouping,
                title="Group-wise Feature Comparison"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        statistics = filtered.groupby(
            grouping
        )[feature].agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max"
        ])

        st.dataframe(
            statistics.round(4),
            use_container_width=True
        )


# =========================================
# TAB 3 — CORRELATION ANALYSIS
# =========================================

with tabs[2]:

    st.header("Feature Correlation Analysis")

    feature_set = st.radio(
        "Feature Set",
        [
            "All Extracted Features",
            "Correlation Filtered Features"
        ],
        horizontal=True
    )

    if feature_set == "All Extracted Features":
        features = all_features
    else:
        features = candidate_features

    training = df[
        df["split"] == "Train"
    ]

    correlation = training[
        features
    ].corr()

    fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Training Feature Correlation Matrix"
    )

    fig.update_layout(height=850)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    threshold = st.slider(
        "Absolute Correlation Threshold",
        min_value=0.50,
        max_value=1.00,
        value=0.95,
        step=0.01
    )

    pairs = []

    for i in range(len(features)):

        for j in range(i + 1, len(features)):

            value = correlation.iloc[i, j]

            if abs(value) >= threshold:

                pairs.append({
                    "Feature A": features[i],
                    "Feature B": features[j],
                    "Correlation": value,
                    "Absolute Correlation": abs(value)
                })

    result = pd.DataFrame(pairs)

    st.metric(
        "Highly Correlated Feature Pairs",
        len(result)
    )

    if not result.empty:

        result = result.sort_values(
            "Absolute Correlation",
            ascending=False
        )

        st.dataframe(
            result.round(6),
            hide_index=True,
            use_container_width=True
        )

    st.info(
        "Highly correlated features may contain "
        "redundant information. Correlation alone "
        "does not prove that two features are "
        "physiologically equivalent."
    )


# =========================================
# TAB 4 — FEATURE SELECTION
# =========================================

with tabs[3]:

    st.header("Feature Selection Results")

    selection_summary = pd.DataFrame({
        "Stage": [
            "Original",
            "Variance Filtered",
            "Correlation Filtered",
            "HR Selected",
            "RR Selected",
            "SpO2 Selected"
        ],
        "Features": [38, 38, 27, 9, 8, 10]
    })

    fig = px.bar(
        selection_summary,
        x="Stage",
        y="Features",
        color="Stage",
        text="Features",
        title="Feature Selection Pipeline"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Target-Specific Feature Selection")

    target = st.selectbox(
        "Physiological Target",
        [
            "Heart Rate",
            "Respiratory Rate",
            "SpO2"
        ]
    )

    selected = {
        "Heart Rate": [
            "ir_spectral_hr",
            "red_spectral_hr",
            "ir_peak_hr",
            "red_peak_hr",
            "ir_mean",
            "ir_std",
            "ir_range",
            "red_spectral_concentration",
            "red_peak_count"
        ],

        "Respiratory Rate": [
            "red_spectral_hr",
            "red_spectral_rr",
            "red_iqr",
            "acc_std",
            "ir_mean",
            "ir_spectral_hr",
            "ir_peak_count",
            "ir_range"
        ],

        "SpO2": [
            "ir_spectral_hr",
            "red_spectral_hr",
            "ir_range",
            "ir_peak_hr",
            "ir_mean",
            "red_peak_hr",
            "ir_std",
            "ir_peak_count",
            "red_spectral_concentration",
            "red_ir_correlation"
        ]
    }

    chosen = selected[target]

    c1, c2 = st.columns(2)

    c1.metric(
        "Selected Features",
        len(chosen)
    )

    c2.metric(
        "Feature Reduction",
        f"{(38-len(chosen))/38*100:.2f}%"
    )

    st.dataframe(
        pd.DataFrame({
            "Selected Feature": chosen
        }),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### Selection Methods")

    methods = pd.DataFrame({
        "Method": [
            "Mutual Information",
            "Recursive Feature Elimination",
            "Random Forest Importance"
        ],
        "Type": [
            "Filter",
            "Wrapper",
            "Embedded"
        ]
    })

    st.dataframe(
        methods,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Features receiving at least two votes "
        "from the three selection methods were "
        "retained in the original research."
    )

    st.caption(
        "These are the reported notebook results, "
        "not newly fitted feature selection models."
    )


# =========================================
# PCA FUNCTION — NUMPY IMPLEMENTATION
# =========================================

@st.cache_data
def calculate_pca(data, features):

    X = data[features].to_numpy(dtype=float)

    train_mask = (
        data["split"].to_numpy() == "Train"
    )

    X_train = X[train_mask]

    if len(X_train) < 2:
        raise ValueError(
            "Insufficient training observations."
        )

    # Training-only standardization
    mean = X_train.mean(axis=0)

    std = X_train.std(axis=0)

    std = np.where(std == 0, 1, std)

    train_scaled = (
        X_train - mean
    ) / std

    all_scaled = (
        X - mean
    ) / std

    # Singular Value Decomposition
    U, S, Vt = np.linalg.svd(
        train_scaled,
        full_matrices=False
    )

    explained_variance = (
        S ** 2
    ) / (len(X_train) - 1)

    explained_ratio = (
        explained_variance
        / explained_variance.sum()
    )

    components = all_scaled @ Vt.T

    return components, explained_ratio, Vt


# =========================================
# TAB 5 — PCA LABORATORY
# =========================================

with tabs[4]:

    st.header("Principal Component Analysis")

    st.write(
        "Reduce high-dimensional physiological "
        "features into principal components."
    )

    pca_set = st.radio(
        "PCA Input Features",
        [
            "Correlation Filtered — 27 Features",
            "All Extracted — 38 Features"
        ]
    )

    if pca_set.startswith("Correlation"):
        features = candidate_features
    else:
        features = all_features

    required = features + ["split"]

    pca_data = df.dropna(
        subset=required
    ).copy()

    finite = np.isfinite(
        pca_data[features].to_numpy(dtype=float)
    ).all(axis=1)

    pca_data = pca_data.loc[finite].copy()

    components, variance, loadings = calculate_pca(
        pca_data,
        features
    )

    cumulative = np.cumsum(variance)

    required_variance = st.slider(
        "Target Explained Variance (%)",
        min_value=70,
        max_value=99,
        value=95
    )

    required_components = int(
        np.searchsorted(
            cumulative,
            required_variance / 100
        ) + 1
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "PC1 Explained Variance",
        f"{variance[0]*100:.2f}%"
    )

    c2.metric(
        "PC2 Explained Variance",
        f"{variance[1]*100:.2f}%"
    )

    c3.metric(
        "Required Components",
        required_components
    )

    variance_df = pd.DataFrame({
        "Components": np.arange(
            1, len(variance) + 1
        ),

        "Explained Variance": variance * 100,

        "Cumulative Variance":
            cumulative * 100
    })

    fig = px.line(
        variance_df,
        x="Components",
        y="Cumulative Variance",
        markers=True,
        title="Cumulative Explained Variance"
    )

    fig.add_hline(
        y=required_variance,
        line_dash="dash",
        line_color="orange",
        annotation_text=(
            f"{required_variance}% variance"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Interactive PCA Projection")

    component_names = [
        f"PC{i+1}"
        for i in range(components.shape[1])
    ]

    for i, name in enumerate(component_names):

        pca_data[name] = components[:, i]

    left, right = st.columns(2)

    with left:

        x_pc = st.selectbox(
            "X-axis Component",
            component_names,
            index=0
        )

    with right:

        y_pc = st.selectbox(
            "Y-axis Component",
            component_names,
            index=1
        )

    color_by = st.selectbox(
        "Color Points By",
        [
            "ring",
            "Experiment",
            "activity_display",
            "split"
        ]
    )

    fig = px.scatter(
        pca_data,
        x=x_pc,
        y=y_pc,
        color=color_by,
        opacity=0.6,
        hover_data=[
            "Experiment",
            "activity_display"
        ],
        title=f"{x_pc} vs {y_pc}"
    )

    fig.update_layout(height=600)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Principal Component Loadings")

    pc = st.selectbox(
        "Select Principal Component",
        component_names
    )

    index = component_names.index(pc)

    loading_df = pd.DataFrame({
        "Feature": features,
        "Loading": loadings[index]
    })

    loading_df["Absolute Loading"] = (
        loading_df["Loading"].abs()
    )

    loading_df = loading_df.sort_values(
        "Absolute Loading",
        ascending=False
    ).head(15)

    fig = px.bar(
        loading_df,
        x="Loading",
        y="Feature",
        orientation="h",
        color="Loading",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        title=f"Top Feature Loadings — {pc}"
    )

    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "PCA is fitted using training participants "
        "only. The same transformation is applied "
        "to testing and treadmill observations."
    )

    st.caption(
        "PCA is independently calculated using "
        "NumPy SVD. Component signs may differ "
        "from the original notebook."
    )


st.divider()

st.caption(
    "HealthRing Research | Feature Engineering "
    "and Dimensionality Reduction"
)