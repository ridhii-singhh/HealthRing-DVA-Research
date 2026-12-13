from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from scipy.stats import wilcoxon, spearmanr

# =========================================
# CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Ring Comparison",
    page_icon="💍",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "final"
FIGURE_DIR = ROOT / "outputs" / "figures"

COLORS = {
    "Reflective": "#38BDF8",
    "Transmissive": "#F59E0B"
}

# =========================================
# LOAD DATA
# =========================================

@st.cache_data
def load_data():

    return pd.read_pickle(
        DATA_DIR / "healthring_final_dataset.pkl"
    )


df = load_data()

# Use only synchronized recordings
paired = df[
    df["pair_id"].notna()
    & df["ring"].isin(["ring1", "ring2"])
    & df["Experiment"].isin(["Health", "Daily"])
].copy()

paired["Geometry"] = paired["ring"].map({
    "ring1": "Reflective",
    "ring2": "Transmissive"
})

paired["activity_display"] = (
    paired["activity_display"].fillna("Unknown")
)

if "relative_motion" not in paired.columns:

    paired["relative_motion"] = (
        paired["acc_rms"]
        / paired["acc_mean"].replace(0, np.nan)
    )

# =========================================
# CREATE PAIRED COMPARISON TABLE
# =========================================

ring1 = paired[
    paired["ring"] == "ring1"
].copy()

ring2 = paired[
    paired["ring"] == "ring2"
].copy()

columns = [
    "pair_id",
    "participant_id",
    "Experiment",
    "activity_display",
    "ir-quality",
    "red-quality",
    "relative_motion"
]

pairs = ring1[columns].merge(
    ring2[columns],
    on=[
        "pair_id",
        "participant_id",
        "Experiment"
    ],
    suffixes=("_r1", "_r2"),
    validate="one_to_one"
)

pairs["Pair_Motion"] = (
    pairs["relative_motion_r1"]
    + pairs["relative_motion_r2"]
) / 2

pairs["IR_Quality_Gap"] = (
    pairs["ir-quality_r1"]
    - pairs["ir-quality_r2"]
)

pairs["Red_Quality_Gap"] = (
    pairs["red-quality_r1"]
    - pairs["red-quality_r2"]
)

# Shared motion categories for both rings
pairs["Motion_Level"] = pd.qcut(
    pairs["Pair_Motion"],
    q=3,
    labels=["Low", "Medium", "High"]
)

# =========================================
# PAGE HEADER
# =========================================

st.title("💍 Ring Comparison and Motion Analysis")

st.write(
    "A synchronized comparison of reflective and "
    "transmissive PPG signal quality across "
    "different motion conditions."
)

st.caption(
    "Only paired Health and Daily recordings are used. "
    "Treadmill recordings are excluded because "
    "the second ring is unavailable."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Synchronized Pairs", len(pairs))

c2.metric(
    "Participants",
    pairs["participant_id"].nunique()
)

c3.metric(
    "Median IR Quality Gap",
    f"{pairs['IR_Quality_Gap'].median():.4f}"
)

c4.metric(
    "Median Red Quality Gap",
    f"{pairs['Red_Quality_Gap'].median():.4f}"
)

tabs = st.tabs([
    "Ring Quality",
    "Motion Analysis",
    "Paired Comparison",
    "Statistical Testing",
    "Research Findings"
])

# =========================================
# TAB 1 — RING QUALITY
# =========================================

with tabs[0]:

    st.header("Signal Quality Distribution")

    wavelength = st.radio(
        "Select Wavelength",
        ["Infrared", "Red"],
        horizontal=True
    )

    quality_col = (
        "ir-quality"
        if wavelength == "Infrared"
        else "red-quality"
    )

    studies = st.multiselect(
        "Experimental Studies",
        ["Health", "Daily"],
        default=["Health", "Daily"]
    )

    filtered = paired[
        paired["Experiment"].isin(studies)
    ].dropna(subset=[quality_col])

    if filtered.empty:

        st.warning("No matching recordings.")

    else:

        left, right = st.columns(2)

        with left:

            fig = px.violin(
                filtered,
                x="Geometry",
                y=quality_col,
                color="Geometry",
                box=True,
                points=False,
                color_discrete_map=COLORS,
                title="Signal Quality Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.histogram(
                filtered,
                x=quality_col,
                color="Geometry",
                barmode="overlay",
                opacity=0.65,
                nbins=40,
                color_discrete_map=COLORS,
                title="Quality Score Histogram"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Quality Statistics")

        summary = filtered.groupby(
            "Geometry"
        )[quality_col].agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max"
        ])

        st.dataframe(
            summary.round(4),
            use_container_width=True
        )

    st.caption(
        "Quality scores are dataset-provided metrics. "
        "They are not clinical accuracy percentages."
    )

# =========================================
# TAB 2 — MOTION ANALYSIS
# =========================================

with tabs[1]:

    st.header("Motion-Dependent Signal Quality")

    motion_data = []

    for ring, geometry in [
        ("r1", "Reflective"),
        ("r2", "Transmissive")
    ]:

        temp = pairs[
            [
                "pair_id",
                "Motion_Level",
                "Pair_Motion",
                f"ir-quality_{ring}",
                f"red-quality_{ring}"
            ]
        ].copy()

        temp = temp.rename(columns={
            f"ir-quality_{ring}": "IR_Quality",
            f"red-quality_{ring}": "Red_Quality"
        })

        temp["Geometry"] = geometry

        motion_data.append(temp)

    motion_df = pd.concat(
        motion_data,
        ignore_index=True
    )

    signal = st.selectbox(
        "Quality Parameter",
        ["IR_Quality", "Red_Quality"]
    )

    fig = px.box(
        motion_df,
        x="Motion_Level",
        y=signal,
        color="Geometry",
        color_discrete_map=COLORS,
        category_orders={
            "Motion_Level": [
                "Low", "Medium", "High"
            ]
        },
        title="Signal Quality Across Motion Levels"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    summary = (
        motion_df.groupby(
            ["Motion_Level", "Geometry"],
            observed=True
        )[signal]
        .median()
        .reset_index()
    )

    fig = px.line(
        summary,
        x="Motion_Level",
        y=signal,
        color="Geometry",
        markers=True,
        color_discrete_map=COLORS,
        category_orders={
            "Motion_Level": [
                "Low", "Medium", "High"
            ]
        },
        title="Median Quality Across Motion Levels"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        summary.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Motion–Quality Relationship")

    fig = px.scatter(
        motion_df,
        x="Pair_Motion",
        y=signal,
        color="Geometry",
        opacity=0.45,
        color_discrete_map=COLORS,
        title="Relative Motion vs Signal Quality"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    correlation_results = []

    for geometry in [
        "Reflective",
        "Transmissive"
    ]:

        subset = motion_df[
            motion_df["Geometry"] == geometry
        ][["Pair_Motion", signal]].dropna()

        rho, _ = spearmanr(
            subset["Pair_Motion"],
            subset[signal]
        )

        correlation_results.append({
            "Geometry": geometry,
            "Spearman Correlation": rho
        })

    st.dataframe(
        pd.DataFrame(
            correlation_results
        ).round(4),
        hide_index=True
    )

    st.info(
        "Negative correlation indicates that "
        "higher motion tends to be associated "
        "with lower signal quality."
    )

    st.caption(
        "Correlations are descriptive. Repeated "
        "windows from the same participant are "
        "not independent observations."
    )

# =========================================
# TAB 3 — PAIRED COMPARISON
# =========================================

with tabs[2]:

    st.header("Synchronized Ring Comparison")

    gap = st.radio(
        "Quality Difference",
        [
            "IR_Quality_Gap",
            "Red_Quality_Gap"
        ],
        horizontal=True
    )

    fig = px.histogram(
        pairs,
        x=gap,
        nbins=50,
        title="Distribution of Paired Quality Differences"
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="orange"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    valid_gap = pairs[gap].dropna()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Reflective Higher",
        f"{(valid_gap > 0).mean()*100:.2f}%"
    )

    c2.metric(
        "Transmissive Higher",
        f"{(valid_gap < 0).mean()*100:.2f}%"
    )

    c3.metric(
        "Equal Scores",
        f"{(valid_gap == 0).mean()*100:.2f}%"
    )

    fig = px.box(
        pairs,
        x="Motion_Level",
        y=gap,
        color="Motion_Level",
        category_orders={
            "Motion_Level": [
                "Low", "Medium", "High"
            ]
        },
        title="Paired Quality Gap Across Motion Levels"
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Participant-Level Differences")

    participant_summary = (
        pairs.groupby("participant_id")[gap]
        .median()
        .reset_index()
    )

    participant_summary["participant_id"] = (
        participant_summary["participant_id"]
        .astype(str)
    )

    participant_summary = (
        participant_summary.sort_values(gap)
    )

    fig = px.bar(
        participant_summary,
        x="participant_id",
        y=gap,
        color=gap,
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        title="Median Quality Difference per Participant"
    )

    fig.update_xaxes(type="category")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Positive difference: reflective score higher. "
        "Negative difference: transmissive score higher."
    )

# =========================================
# TAB 4 — STATISTICAL TESTING
# =========================================

with tabs[3]:

    st.header("Statistical Hypothesis Testing")

    st.markdown("""
    **Test:** Wilcoxon signed-rank test

    **Null hypothesis (H₀):**
    Participant-level paired quality differences
    are centered at zero under the test assumptions.

    **Alternative hypothesis (H₁):**
    A systematic paired quality difference exists.

    **Multiple testing correction:** Bonferroni
    """)

    participant_differences = (
        pairs.groupby("participant_id")[
            [
                "IR_Quality_Gap",
                "Red_Quality_Gap"
            ]
        ].median()
    )

    results = []

    for name, column in [
        ("Infrared", "IR_Quality_Gap"),
        ("Red", "Red_Quality_Gap")
    ]:

        values = (
            participant_differences[column]
            .dropna()
        )

        if len(values) == 0:

            statistic = np.nan
            p_value = np.nan

        elif np.all(values == 0):

            statistic = 0.0
            p_value = 1.0

        else:

            statistic, p_value = wilcoxon(
                values,
                alternative="two-sided"
            )

        adjusted = min(
            p_value * 2, 1.0
        ) if np.isfinite(p_value) else np.nan

        results.append({
            "Wavelength": name,
            "Participants": len(values),
            "Median Difference": values.median(),
            "Test Statistic": statistic,
            "P-value": p_value,
            "Adjusted P-value": adjusted
        })

    results_df = pd.DataFrame(results)

    alpha = st.select_slider(
        "Significance Level",
        options=[0.01, 0.05, 0.10],
        value=0.05
    )

    results_df["Conclusion"] = np.where(
        results_df["Adjusted P-value"].isna(),
        "Unavailable",
        np.where(
            results_df["Adjusted P-value"] < alpha,
            "Significant",
            "Not Significant"
        )
    )

    st.dataframe(
        results_df.round(6),
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        results_df,
        x="Wavelength",
        y="Adjusted P-value",
        color="Conclusion",
        text_auto=".4f",
        title="Adjusted Statistical Significance"
    )

    fig.add_hline(
        y=alpha,
        line_dash="dash",
        line_color="orange",
        annotation_text=f"Alpha = {alpha}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Original Research Results")

    original_results = pd.DataFrame({
        "Wavelength": ["Infrared", "Red"],
        "Adjusted P-value": [
            0.012390,
            0.168131
        ],
        "Conclusion": [
            "Significant",
            "Not Significant"
        ]
    })

    st.dataframe(
        original_results,
        hide_index=True
    )

    st.caption(
        "Original conclusions use alpha = 0.05. "
        "The interactive test is recalculated "
        "from the local paired dataset."
    )

    st.info(
        "Testing uses participant-level median "
        "differences rather than treating all "
        "recording windows as independent samples."
    )

# =========================================
# TAB 5 — RESEARCH FINDINGS
# =========================================

with tabs[4]:

    st.header("Research Findings")

    st.success(
        "Finding 1: Both rings showed decreasing "
        "median signal quality across increasing "
        "relative motion categories."
    )

    st.success(
        "Finding 2: Reflective infrared quality "
        "showed a statistically significant "
        "participant-level difference."
    )

    st.info(
        "Finding 3: Red wavelength quality "
        "difference was not statistically significant "
        "at the 5% significance level."
    )

    st.warning(
        "Finding 4: Neither ring can be declared "
        "universally superior across all physiological "
        "parameters and experimental conditions."
    )

    st.subheader("Research Limitations")

    st.markdown("""
    - Motion levels are relative analytical categories.
    - Signal quality does not directly equal
      physiological prediction accuracy.
    - The paired cohort contains 30 participants.
    - Statistical association does not establish causation.
    - Cross-device and clinical validation remain necessary.
    """)

    st.subheader("Original Research Visualizations")

    images = sorted([
        path for path in FIGURE_DIR.glob("*.png")
        if "quality" in path.stem.lower()
        or "motion" in path.stem.lower()
        or "paired" in path.stem.lower()
    ])

    if images:

        selected_image = st.selectbox(
            "Select Original Research Figure",
            images,
            format_func=lambda p: (
                p.stem.replace("_", " ").title()
            )
        )

        st.image(
            str(selected_image),
            use_container_width=True
        )

    else:

        st.warning(
            "Matching original figures not found."
        )

st.divider()

st.caption(
    "HealthRing Research | Cross-Geometry "
    "Signal Quality Analysis"
)