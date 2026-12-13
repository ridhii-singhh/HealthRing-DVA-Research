from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# =========================================
# CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Model Performance",
    page_icon="🎯",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"

COLORS = {
    "Reflective": "#38BDF8",
    "Transmissive": "#F59E0B"
}

TARGETS = {
    "Heart Rate": "hr",
    "Respiratory Rate": "resp_rr",
    "Oxygen Saturation (SpO2)": "spo2"
}

UNITS = {
    "hr": "BPM",
    "resp_rr": "breaths/min",
    "spo2": "percentage points"
}

# =========================================
# AUTOMATIC RESULT TABLE LOADING
# =========================================

@st.cache_data
def load_result_table():

    required = {
        "Target",
        "Geometry",
        "Model",
        "Feature_Set",
        "Samples",
        "MAE",
        "RMSE",
        "R2"
    }

    candidates = []

    for path in TABLE_DIR.rglob("*.csv"):

        try:
            columns = set(
                pd.read_csv(path, nrows=0).columns
            )

            if required.issubset(columns):

                table = pd.read_csv(path)

                candidates.append(
                    (table, path.name)
                )

        except Exception:
            continue

    if not candidates:
        return None, None

    # Prefer the table covering the most model configurations
    candidates.sort(
        key=lambda item: len(
            item[0][
                [
                    "Target",
                    "Geometry",
                    "Model",
                    "Feature_Set"
                ]
            ].drop_duplicates()
        ),
        reverse=True
    )

    return candidates[0]


results, source_file = load_result_table()

# =========================================
# HEADER
# =========================================

st.title("🎯 Model Performance and Evaluation")

st.write(
    "Evaluate physiological prediction models "
    "across ring geometries, feature sets "
    "and physiological targets."
)

st.info(
    "This page displays previously computed "
    "experimental results. It does not retrain "
    "models or perform live inference."
)

if results is None:

    st.error(
        "Model evaluation results were not found "
        "inside outputs/tables."
    )

    st.write(
        "Please verify that Notebook 05 result "
        "CSV files are available."
    )

    st.stop()

st.caption(f"Data source: {source_file}")

for column in ["MAE", "RMSE", "R2"]:

    results[column] = pd.to_numeric(
        results[column],
        errors="coerce"
    )

# =========================================
# MAIN PERFORMANCE METRICS
# =========================================

def best_mae(target, geometry):

    subset = results[
        (results["Target"] == target)
        & (results["Geometry"] == geometry)
    ].dropna(subset=["MAE"])

    if subset.empty:
        return None

    return subset.loc[
        subset["MAE"].idxmin()
    ]


best_hr = best_mae("hr", "Reflective")
best_rr = best_mae("resp_rr", "Reflective")
best_spo2 = best_mae("spo2", "Reflective")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Best Reflective HR MAE",
    f"{best_hr['MAE']:.2f} BPM"
    if best_hr is not None else "N/A"
)

c2.metric(
    "Best Reflective RR MAE",
    f"{best_rr['MAE']:.2f}"
    if best_rr is not None else "N/A"
)

c3.metric(
    "Best Reflective SpO2 MAE",
    f"{best_spo2['MAE']:.2f}"
    if best_spo2 is not None else "N/A"
)

c4.metric(
    "Evaluation Configurations",
    len(results)
)

st.caption(
    "Best values are observed holdout results "
    "among evaluated configurations, not "
    "independently validated model selections."
)

tabs = st.tabs([
    "Model Comparison",
    "Feature Set Evaluation",
    "Ring Performance",
    "Evaluation Metrics",
    "Error Analysis",
    "Research Conclusions"
])

# =========================================
# TAB 1 — MODEL COMPARISON
# =========================================

with tabs[0]:

    st.header("Interactive Model Comparison")

    target_name = st.selectbox(
        "Physiological Target",
        list(TARGETS.keys()),
        key="model_target"
    )

    target = TARGETS[target_name]

    geometry = st.radio(
        "Ring Geometry",
        ["Reflective", "Transmissive", "Both"],
        horizontal=True
    )

    metric = st.radio(
        "Evaluation Metric",
        ["MAE", "RMSE", "R2"],
        horizontal=True
    )

    filtered = results[
        results["Target"] == target
    ].copy()

    if geometry != "Both":

        filtered = filtered[
            filtered["Geometry"] == geometry
        ]

    model_options = sorted(
        filtered["Model"].dropna().unique()
    )

    selected_models = st.multiselect(
        "Select Models",
        model_options,
        default=model_options
    )

    filtered = filtered[
        filtered["Model"].isin(selected_models)
    ]

    filtered = filtered.dropna(
        subset=[metric]
    )

    filtered["Configuration"] = (
        filtered["Model"]
        + " | "
        + filtered["Feature_Set"]
    )

    ascending = metric != "R2"

    filtered = filtered.sort_values(
        metric,
        ascending=ascending
    )

    if filtered.empty:

        st.warning("No matching model results.")

    else:

        fig = px.bar(
            filtered,
            x=metric,
            y="Configuration",
            color="Geometry",
            barmode="group",
            orientation="h",
            text_auto=".3f",
            color_discrete_map=COLORS,
            title=f"{target_name}: {metric} Comparison"
        )

        fig.update_layout(
            height=max(
                450,
                filtered["Configuration"].nunique() * 48
            )
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        best = filtered.iloc[0]

        left, right = st.columns(2)

        left.metric(
            f"Best Observed {metric}",
            f"{best[metric]:.4f}"
        )

        right.metric(
            "Model",
            best["Model"]
        )

        st.write(
            "Feature set:",
            best["Feature_Set"]
        )

        st.dataframe(
            filtered.drop(
                columns=["Configuration"]
            ).round(4),
            hide_index=True,
            use_container_width=True
        )

    st.caption(
        "Lower MAE and RMSE are better. "
        "Higher R2 is better."
    )

# =========================================
# TAB 2 — FEATURE SET EVALUATION
# =========================================

with tabs[1]:

    st.header("Effect of Feature Selection")

    st.write(
        "Compare Random Forest models trained "
        "using different feature representations."
    )

    target_name = st.selectbox(
        "Select Target",
        list(TARGETS.keys()),
        key="feature_target"
    )

    target = TARGETS[target_name]

    rf = results[
        (results["Target"] == target)
        & (results["Model"] == "Random Forest")
        & results["Feature_Set"].isin([
            "All Features",
            "Correlation Filtered",
            "Selected Features"
        ])
    ].copy()

    fig = px.bar(
        rf,
        x="Feature_Set",
        y="MAE",
        color="Geometry",
        barmode="group",
        text_auto=".3f",
        color_discrete_map=COLORS,
        category_orders={
            "Feature_Set": [
                "All Features",
                "Correlation Filtered",
                "Selected Features"
            ]
        },
        title="Feature Set vs Prediction Error"
    )

    fig.update_layout(
        yaxis_title=f"MAE ({UNITS[target]})"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    selected_counts = {
        "hr": 9,
        "resp_rr": 8,
        "spo2": 10
    }

    counts = pd.DataFrame({
        "Feature Set": [
            "All Features",
            "Correlation Filtered",
            "Selected Features"
        ],
        "Features": [
            38,
            27,
            selected_counts[target]
        ]
    })

    fig = px.bar(
        counts,
        x="Feature Set",
        y="Features",
        color="Feature Set",
        text="Features",
        title="Feature Dimensionality Reduction"
    )

    fig.update_layout(
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.metric(
        "Target-Specific Feature Reduction",
        f"{(38-selected_counts[target])/38*100:.2f}%"
    )

    st.dataframe(
        rf.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Feature selection reduces dimensionality, "
        "but does not guarantee improved prediction "
        "performance or measured runtime savings."
    )

# =========================================
# TAB 3 — RING PERFORMANCE
# =========================================

with tabs[2]:

    st.header("Reflective vs Transmissive Performance")

    feature_set = st.selectbox(
        "Feature Representation",
        [
            "All Features",
            "Correlation Filtered",
            "Selected Features"
        ],
        key="ring_feature_set"
    )

    rf = results[
        (results["Model"] == "Random Forest")
        & (results["Feature_Set"] == feature_set)
    ]

    cols = st.columns(3)

    for col, (name, target) in zip(
        cols, TARGETS.items()
    ):

        with col:

            subset = rf[
                rf["Target"] == target
            ]

            fig = px.bar(
                subset,
                x="Geometry",
                y="MAE",
                color="Geometry",
                text_auto=".2f",
                color_discrete_map=COLORS,
                title=name
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title=None,
                yaxis_title=UNITS[target]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Complete Comparison")

    st.dataframe(
        rf.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("""
    **Original research findings:**

    - Reflective HR estimation achieved lower MAE.
    - Respiratory rate showed limited improvement.
    - SpO2 machine-learning models did not
      outperform the median baseline in MAE.
    """)

    st.warning(
        "Errors for different physiological targets "
        "have different units and should not be "
        "directly compared as equivalent quantities."
    )

# =========================================
# TAB 4 — EVALUATION METRICS
# =========================================

with tabs[3]:

    st.header("Understanding Evaluation Metrics")

    st.subheader("Mean Absolute Error")

    st.latex(
        r"MAE=\frac{1}{n}\sum_{i=1}^{n}"
        r"|y_i-\hat{y}_i|"
    )

    st.write(
        "Average absolute difference between "
        "reference and predicted values."
    )

    st.subheader("Root Mean Squared Error")

    st.latex(
        r"RMSE=\sqrt{\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
    )

    st.write(
        "Gives greater penalty to larger errors."
    )

    st.subheader("Coefficient of Determination")

    st.latex(
        r"R^2=1-\frac{\sum(y_i-\hat{y}_i)^2}"
        r"{\sum(y_i-\bar{y})^2}"
    )

    st.write(
        "Measures squared-error performance "
        "relative to the reference mean benchmark."
    )

    st.subheader("Interactive Metric Demonstration")

    st.caption(
        "Illustrative example, not actual "
        "research predictions."
    )

    reference = np.array([
        70, 75, 80, 85, 90
    ])

    error = st.slider(
        "Systematic Prediction Error",
        min_value=-30,
        max_value=30,
        value=5
    )

    predicted = reference + error

    mae = np.mean(
        np.abs(reference - predicted)
    )

    rmse = np.sqrt(
        np.mean(
            (reference - predicted) ** 2
        )
    )

    r2 = 1 - (
        np.sum((reference-predicted)**2)
        / np.sum(
            (reference-reference.mean())**2
        )
    )

    left, middle, right = st.columns(3)

    left.metric("MAE", f"{mae:.2f}")
    middle.metric("RMSE", f"{rmse:.2f}")
    right.metric("R2", f"{r2:.3f}")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(range(1, 6)),
            y=reference,
            mode="lines+markers",
            name="Reference"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=list(range(1, 6)),
            y=predicted,
            mode="lines+markers",
            name="Predicted"
        )
    )

    fig.update_layout(
        title="Reference vs Example Predictions",
        xaxis_title="Observation",
        yaxis_title="Heart Rate (BPM)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "R2 is not classification accuracy. "
        "Negative R2 values are possible."
    )

# =========================================
# TAB 5 — ERROR ANALYSIS
# =========================================

with tabs[4]:

    st.header("Detailed Prediction Error Analysis")

    st.write(
        "Explore the original prediction-error "
        "visualizations generated by Notebook 05."
    )

    keywords = [
        "prediction",
        "error",
        "residual",
        "bland",
        "external",
        "treadmill",
        "baseline",
        "model_performance"
    ]

    figures = sorted([
        path
        for path in FIGURE_DIR.glob("*.png")
        if any(
            word in path.stem.lower()
            for word in keywords
        )
    ])

    if figures:

        selected = st.selectbox(
            "Select Research Visualization",
            figures,
            format_func=lambda p: (
                p.stem.replace("_", " ").title()
            )
        )

        st.image(
            str(selected),
            use_container_width=True
        )

        st.caption(
            f"Original notebook output: "
            f"{selected.name}"
        )

    else:

        st.warning(
            "Prediction error figures not found."
        )

    st.subheader("Error Analysis Interpretation")

    st.markdown("""
    **Motion-wise prediction errors**

    Help investigate whether physiological
    estimation becomes less reliable during motion.

    **Participant-wise prediction errors**

    Help identify variation in model performance
    across unseen individuals.

    **External treadmill evaluation**

    Investigates generalization to a different
    experimental condition. It does not establish
    cross-device or clinical generalization.
    """)

# =========================================
# TAB 6 — RESEARCH CONCLUSIONS
# =========================================

with tabs[5]:

    st.header("Machine Learning Research Findings")

    st.success(
        "Heart rate: Random Forest demonstrated "
        "the strongest improvement over "
        "the median baseline."
    )

    st.info(
        "Respiratory rate: Prediction improvement "
        "was modest, with limited explained variance."
    )

    st.warning(
        "SpO2: The median baseline achieved "
        "lower MAE than the evaluated "
        "machine-learning models."
    )

    st.subheader("Original All-Feature RF Results")

    summary = pd.DataFrame({
        "Target": ["HR", "RR", "SpO2"],
        "Reflective MAE": [
            5.2300,
            4.4143,
            2.0831
        ],
        "Transmissive MAE": [
            8.3025,
            4.5730,
            1.9952
        ],
        "Unit": [
            "BPM",
            "breaths/min",
            "percentage points"
        ]
    })

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Participant-Wise Evaluation")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Participants", 24)
    c2.metric("Internal Test Participants", 6)
    c3.metric("External Cohort Participants", 20)

    st.caption(
        "External cohort availability does not "
        "itself establish successful generalization."
    )

    st.subheader("Limitations")

    st.markdown("""
    - Limited number of held-out participants.
    - Weak respiratory-rate and SpO2 estimation.
    - Broader hardware validation is required.
    - No clinical validation has been performed.
    - Live inference is not enabled on this page.
    """)

st.divider()

st.caption(
    "HealthRing Research | Machine Learning Evaluation | "
    "Academic research prototype"
)