from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from utils.preprocessing import (
    SimpleImputer,
    KNNImputer,
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
    KBinsDiscretizer,
    GroupShuffleSplit,
    mean_absolute_error,
    mean_squared_error
)

# =========================================
# CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Data Preprocessing",
    page_icon="⚙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "final"
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"


@st.cache_data
def load_data():
    return pd.read_pickle(
        DATA_DIR / "healthring_final_dataset.pkl"
    )


df = load_data()

st.title("⚙️ Data Preprocessing Laboratory")

st.write(
    "Explore how different data cleaning and "
    "transformation techniques affect physiological data."
)

st.info(
    "All interactive transformations are experimental. "
    "The original research dataset remains unchanged."
)

tabs = st.tabs([
    "Data Cleaning",
    "Imputation",
    "Outlier Handling",
    "Feature Scaling",
    "Encoding",
    "Discretization"
])

# =========================================
# TAB 1 — DATA CLEANING
# =========================================

with tabs[0]:

    st.header("Data Cleaning and Selection")

    st.caption(
        "Results from the completed data cleaning notebooks."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Windows", "7,062")
    c2.metric("Selected Windows", f"{len(df):,}")
    c3.metric("Excluded Windows", f"{7062-len(df):,}")

    c4.metric(
        "Retention Rate",
        f"{len(df)/7062*100:.2f}%"
    )

    cleaning_data = pd.DataFrame({
        "Stage": [
            "Original Dataset",
            "Selected Dataset"
        ],
        "Windows": [7062, len(df)]
    })

    fig = px.bar(
        cleaning_data,
        x="Stage",
        y="Windows",
        color="Stage",
        text="Windows",
        title="Data Selection Summary"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Temporal Synchronization")

    overlap_data = pd.DataFrame({
        "Overlap Threshold": [
            "70%", "80%", "90%", "95%"
        ],
        "Matched Pairs": [
            1792, 1718, 1703, 1701
        ]
    })

    fig = px.line(
        overlap_data,
        x="Overlap Threshold",
        y="Matched Pairs",
        markers=True,
        text="Matched Pairs",
        title="Temporal Matching Sensitivity"
    )

    fig.update_traces(textposition="top center")

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "95% temporal overlap was selected for "
        "the primary paired-ring analysis."
    )

    st.subheader("Signal Integrity Validation")

    audit = pd.DataFrame({
        "Status": [
            "Valid",
            "Non-finite",
            "Flatline"
        ],
        "Count": [
            63341, 115, 102
        ]
    })

    fig = px.pie(
        audit,
        names="Status",
        values="Count",
        hole=0.5,
        title="63,558 Signal Integrity Checks"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Passing integrity checks does not mean "
        "that a signal is completely noise-free."
    )

    st.subheader("Cleaning Decisions")

    decisions = pd.DataFrame({
        "Operation": [
            "Session-aware duplicate detection",
            "Sampling consistency validation",
            "Temporal synchronization",
            "Activity mismatch removal",
            "Paired signal validation",
            "Treadmill signal validation"
        ],
        "Result": [
            "0 duplicate flags",
            "7,062 consistent records",
            "1,701 initial pairs",
            "1 conflicting pair removed",
            "1,687 final pairs",
            "2,564 selected windows"
        ]
    })

    st.dataframe(
        decisions,
        hide_index=True,
        use_container_width=True
    )

# =========================================
# TAB 2 — IMPUTATION
# =========================================

with tabs[1]:

    st.header("Missing Value Imputation")

    st.write(
        "Compare methods for reconstructing "
        "artificially missing feature values."
    )

    st.success(
        "The original 38 extracted features "
        "contain zero missing values."
    )

    features = [
        "ir_mean",
        "ir_std",
        "red_mean",
        "red_std",
        "acc_rms",
        "acc_jerk_rms",
        "ratio_of_ratios",
        "ir_spectral_hr"
    ]

    available = df[features].dropna().copy()

    st.subheader("Experiment Settings")

    left, right = st.columns(2)

    with left:

        missing_pct = st.slider(
            "Artificial Missing Percentage",
            min_value=5,
            max_value=40,
            value=10,
            step=5
        )

    with right:

        neighbors = st.slider(
            "KNN Neighbors",
            min_value=2,
            max_value=15,
            value=5
        )

    if st.button(
        "Run Imputation Experiment",
        key="run_imputation"
    ):

        with st.spinner("Evaluating imputation methods..."):

            groups = df.loc[
                available.index,
                "participant_id"
            ]

            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=42
            )

            train_idx, test_idx = next(
                splitter.split(
                    available,
                    groups=groups
                )
            )

            train = available.iloc[train_idx]
            test = available.iloc[test_idx]

            scaler = StandardScaler()

            train_scaled = scaler.fit_transform(train)
            test_scaled = scaler.transform(test)

            rng = np.random.default_rng(42)

            mask = rng.random(
                test_scaled.shape
            ) < missing_pct / 100

            masked_data = test_scaled.copy()
            masked_data[mask] = np.nan

            methods = {
                "Mean": SimpleImputer(
                    strategy="mean"
                ),

                "Median": SimpleImputer(
                    strategy="median"
                ),

                "KNN": KNNImputer(
                    n_neighbors=neighbors
                )
            }

            results = []

            for name, imputer in methods.items():

                imputer.fit(train_scaled)

                reconstructed = imputer.transform(
                    masked_data
                )

                actual = test_scaled[mask]
                predicted = reconstructed[mask]

                results.append({
                    "Method": name,

                    "MAE": mean_absolute_error(
                        actual, predicted
                    ),

                    "RMSE": np.sqrt(
                        mean_squared_error(
                            actual, predicted
                        )
                    )
                })

            result = pd.DataFrame(results)

            st.session_state["imputation_result"] = result

            st.session_state["masked_count"] = int(
                mask.sum()
            )

    if "imputation_result" in st.session_state:

        result = st.session_state[
            "imputation_result"
        ]

        st.metric(
            "Artificially Masked Values",
            st.session_state["masked_count"]
        )

        fig = px.bar(
            result,
            x="Method",
            y=["MAE", "RMSE"],
            barmode="group",
            title="Imputation Error Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            result.round(4),
            hide_index=True
        )

        best = result.loc[
            result["RMSE"].idxmin(),
            "Method"
        ]

        st.success(
            f"Lowest RMSE in this experiment: {best}"
        )

    st.caption(
        "Errors are calculated in standardized feature "
        "units. This interactive experiment may differ "
        "from the original notebook experiment."
    )

    st.subheader("Original Research Results")

    original = pd.DataFrame({
        "Method": ["Mean", "Median", "KNN"],
        "MAE": [0.520196, 0.474753, 0.254841],
        "RMSE": [0.780487, 0.807962, 0.554509]
    })

    st.dataframe(
        original,
        hide_index=True
    )

# =========================================
# TAB 3 — OUTLIER HANDLING
# =========================================

with tabs[2]:

    st.header("Interactive Outlier Handling")

    st.write(
        "Investigate the effect of IQR-based "
        "outlier detection and capping."
    )

    feature = st.selectbox(
        "Select Feature",
        [
            "ir_std",
            "red_std",
            "acc_rms",
            "acc_jerk_rms",
            "ratio_of_ratios"
        ],
        key="outlier_feature"
    )

    multiplier = st.slider(
        "IQR Multiplier",
        min_value=1.0,
        max_value=4.0,
        value=1.5,
        step=0.1
    )

    values = df[feature].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    outliers = (
        (values < lower) |
        (values > upper)
    )

    capped = values.clip(
        lower=lower,
        upper=upper
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Flagged Values",
        int(outliers.sum())
    )

    c2.metric(
        "Flagged Percentage",
        f"{outliers.mean()*100:.2f}%"
    )

    c3.metric(
        "Lower Bound",
        f"{lower:,.2f}"
    )

    c4.metric(
        "Upper Bound",
        f"{upper:,.2f}"
    )

    comparison = pd.DataFrame({
        "Original": values.to_numpy(),
        "Capped": capped.to_numpy()
    })

    fig = go.Figure()

    fig.add_trace(
        go.Box(
            y=comparison["Original"],
            name="Original"
        )
    )

    fig.add_trace(
        go.Box(
            y=comparison["Capped"],
            name="After Capping"
        )
    )

    fig.update_layout(
        title=f"Before and After Capping: {feature}",
        yaxis_title=feature
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistical Comparison")

    st.dataframe(
        comparison.describe().round(4),
        use_container_width=True
    )

    st.warning(
        "Outliers are not necessarily incorrect values. "
        "High-motion observations were preserved in "
        "the original research dataset."
    )

    st.caption(
        "Bounds here are calculated for descriptive "
        "demonstration, not model training."
    )

# =========================================
# TAB 4 — FEATURE SCALING
# =========================================

with tabs[3]:

    st.header("Normalization and Standardization")

    feature = st.selectbox(
        "Choose Numerical Feature",
        [
            "ir_mean",
            "ir_std",
            "red_mean",
            "acc_rms",
            "ratio_of_ratios",
            "ir_spectral_hr"
        ],
        key="scaling_feature"
    )

    method = st.radio(
        "Scaling Technique",
        [
            "Min-Max Normalization",
            "Standardization",
            "Robust Scaling"
        ],
        horizontal=True
    )

    values = df[feature].dropna()

    train_values = df.loc[
        df["split"] == "Train",
        [feature]
    ].dropna()

    scalers = {

        "Min-Max Normalization":
            MinMaxScaler(),

        "Standardization":
            StandardScaler(),

        "Robust Scaling":
            RobustScaler()
    }

    scaler = scalers[method]

    scaler.fit(train_values)

    transformed = scaler.transform(
        values.to_frame()
    ).flatten()

    comparison = pd.DataFrame({
        "Original": values.to_numpy(),
        "Transformed": transformed
    })

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            comparison,
            x="Original",
            nbins=50,
            title="Before Scaling"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.histogram(
            comparison,
            x="Transformed",
            nbins=50,
            title="After Scaling"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Before and After Statistics")

    st.dataframe(
        comparison.describe().round(4),
        use_container_width=True
    )

    if method == "Min-Max Normalization":

        st.latex(
            r"x'=\frac{x-x_{min}}{x_{max}-x_{min}}"
        )

    elif method == "Standardization":

        st.latex(
            r"z=\frac{x-\mu}{\sigma}"
        )

    else:

        st.latex(
            r"x'=\frac{x-Median}{IQR}"
        )

    st.info(
        "Scaling parameters are fitted using training "
        "participants only. Test values may fall outside "
        "the original training range."
    )

# =========================================
# TAB 5 — CATEGORICAL ENCODING
# =========================================

with tabs[4]:

    st.header("Categorical Data Encoding")

    method = st.radio(
        "Encoding Method",
        [
            "Label Encoding",
            "One-Hot Encoding",
            "Ordinal Encoding"
        ],
        horizontal=True
    )

    if method == "Label Encoding":

        preview = df[["ring"]].drop_duplicates().copy()

        preview["Encoded"] = preview["ring"].map({
            "ring1": 0,
            "ring2": 1
        })

        st.dataframe(
            preview,
            hide_index=True
        )

        st.info(
            "Numerical labels identify categories. "
            "They do not establish sensor superiority."
        )

    elif method == "One-Hot Encoding":

        feature = st.selectbox(
            "Categorical Variable",
            ["Experiment", "activity_display"]
        )

        categories = df[[feature]].drop_duplicates()

        encoded = pd.get_dummies(
            categories[feature],
            prefix=feature,
            dtype=int
        )

        result = pd.concat(
            [categories, encoded],
            axis=1
        )

        st.dataframe(
            result,
            hide_index=True,
            use_container_width=True
        )

        st.metric(
            "Generated Binary Columns",
            encoded.shape[1]
        )

    else:

        ordinal = pd.DataFrame({
            "Motion Category": [
                "Low", "Medium", "High"
            ],
            "Encoded Value": [0, 1, 2]
        })

        st.dataframe(
            ordinal,
            hide_index=True
        )

        st.info(
            "Ordinal encoding preserves the meaningful "
            "ordering of motion categories."
        )

# =========================================
# TAB 6 — DISCRETIZATION
# =========================================

with tabs[5]:

    st.header("Interactive Data Discretization")

    st.write(
        "Convert continuous relative motion values "
        "into discrete motion categories."
    )

    strategy_name = st.selectbox(
        "Discretization Technique",
        [
            "Equal-Width",
            "Equal-Frequency",
            "K-Means"
        ]
    )

    strategy_map = {
        "Equal-Width": "uniform",
        "Equal-Frequency": "quantile",
        "K-Means": "kmeans"
    }

    n_bins = st.slider(
        "Number of Bins",
        min_value=2,
        max_value=6,
        value=3
    )

    motion = df[["relative_motion"]].dropna()

    train_motion = df.loc[
        df["split"] == "Train",
        ["relative_motion"]
    ].dropna()

    discretizer = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy=strategy_map[strategy_name],
        subsample=None
    )

    discretizer.fit(train_motion)

    bins = discretizer.transform(
        motion
    ).astype(int).flatten()

    actual_bins = int(discretizer.n_bins_[0])

    if actual_bins == 3:
        labels = ["Low", "Medium", "High"]
    else:
        labels = [
            f"Bin {i+1}"
            for i in range(actual_bins)
        ]

    result = motion.copy()

    result["Category"] = [
        labels[i] for i in bins
    ]

    counts = (
        result["Category"]
        .value_counts()
        .reindex(labels, fill_value=0)
        .rename_axis("Motion Category")
        .reset_index(name="Records")
    )

    fig = px.bar(
        counts,
        x="Motion Category",
        y="Records",
        color="Motion Category",
        text="Records",
        title="Discretized Motion Distribution"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        result,
        x="relative_motion",
        color="Category",
        nbins=60,
        title="Motion Values by Assigned Category"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Calculated Bin Boundaries")

    edges = discretizer.bin_edges_[0]

    boundaries = pd.DataFrame({
        "Category": labels,
        "Training Lower Boundary": edges[:-1],
        "Training Upper Boundary": edges[1:]
    })

    st.dataframe(
        boundaries.round(6),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Motion groups are relative analytical categories, "
        "not clinically calibrated physical thresholds."
    )

st.divider()

st.caption(
    "HealthRing Research | Data Visualization and Analysis | "
    "Academic research prototype"
)