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
    page_title="Knowledge Transfer",
    page_icon="🧠",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"

TARGET_NAMES = {
    "hr": "Heart Rate",
    "resp_rr": "Respiratory Rate",
    "spo2": "SpO2"
}

UNITS = {
    "hr": "BPM",
    "resp_rr": "breaths/min",
    "spo2": "percentage points"
}

# =========================================
# ORIGINAL RESEARCH RESULTS
# =========================================

results = pd.DataFrame({
    "Target": ["hr", "resp_rr", "spo2"],

    "Reflective Only": [
        5.2337,
        4.4413,
        2.0859
    ],

    "Distilled Reflective": [
        5.9045,
        4.4631,
        2.1346
    ]
})

results["MAE Change"] = (
    results["Distilled Reflective"]
    - results["Reflective Only"]
)

results["Improvement (%)"] = (
    (
        results["Reflective Only"]
        - results["Distilled Reflective"]
    )
    / results["Reflective Only"]
    * 100
)

results["Parameter"] = results["Target"].map(
    TARGET_NAMES
)

# =========================================
# PAGE HEADER
# =========================================

st.title("🧠 Cross-Geometry Knowledge Transfer")

st.subheader(
    "Can a Transmissive Ring Teach a Reflective Ring?"
)

st.write(
    "Investigating whether physiological information "
    "learned from transmissive PPG can improve "
    "reflective PPG prediction models."
)

st.caption(
    "Results reproduced from the reported "
    "Notebook 05 experimental outputs."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Physiological Targets", 3)
c2.metric("Teacher Contribution", "30%")
c3.metric("Teacher Validation", "5 Folds")

c4.metric(
    "Improved Targets",
    f"{(results['Improvement (%)'] > 0).sum()}/3"
)

st.warning(
    "The evaluated knowledge-transfer configuration "
    "increased prediction MAE for all three targets."
)

tabs = st.tabs([
    "Teacher–Student Architecture",
    "Distillation Results",
    "Interactive Simulation",
    "Negative Transfer Analysis",
    "Future Research"
])

# =========================================
# TAB 1 — ARCHITECTURE
# =========================================

with tabs[0]:

    st.header("Teacher–Student Learning Framework")

    st.graphviz_chart("""
    digraph Distillation {

        rankdir=TB;

        node [
            shape=box,
            style="rounded,filled",
            fontname="Arial",
            fontcolor="white",
            color="#334155"
        ];

        edge [color="#64748B"];

        A [
            label="Transmissive Ring Features",
            fillcolor="#B45309"
        ];

        B [
            label="Teacher Random Forest",
            fillcolor="#B45309"
        ];

        C [
            label="Out-of-Fold Teacher Predictions",
            fillcolor="#92400E"
        ];

        D [
            label="Ground Truth References",
            fillcolor="#047857"
        ];

        E [
            label="Mixed Training Targets",
            fillcolor="#475569"
        ];

        F [
            label="Reflective Ring Features",
            fillcolor="#0369A1"
        ];

        G [
            label="Student Random Forest",
            fillcolor="#0369A1"
        ];

        H [
            label="HR / RR / SpO2 Predictions",
            fillcolor="#047857"
        ];

        A -> B;
        B -> C;
        C -> E [label="30%"];
        D -> E [label="70%"];
        E -> G;
        F -> G;
        G -> H;
    }
    """)

    st.subheader("Distillation Equation")

    st.latex(
        r"y_{mixed}=(1-\alpha)y_{actual}"
        r"+\alpha y_{teacher}"
    )

    st.latex(r"\alpha=0.30")

    st.write(
        "The student model is trained using reflective "
        "features and a combination of actual reference "
        "values and teacher predictions."
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### Training Phase")

        st.markdown("""
        - Synchronized ring recordings.
        - Transmissive teacher model.
        - Participant-wise out-of-fold predictions.
        - Mixed training targets.
        - Reflective student training.
        """)

    with right:

        st.markdown("### Inference Phase")

        st.markdown("""
        - Only reflective ring features are required.
        - The trained student produces predictions.
        - Transmissive ring input is not required.
        - Actual deployment requires model validation.
        """)

    st.subheader("Participant-Wise Teacher Validation")

    folds = np.ones((5, 5))

    for i in range(5):
        folds[i, i] = 0

    fig = px.imshow(
        folds,
        x=[f"Group {i+1}" for i in range(5)],
        y=[f"Fold {i+1}" for i in range(5)],
        color_continuous_scale=[
            [0, "#F59E0B"],
            [1, "#38BDF8"]
        ],
        zmin=0,
        zmax=1,
        aspect="auto"
    )

    fig.update_traces(
        text=np.where(
            folds == 1,
            "Train",
            "Validation"
        ),
        texttemplate="%{text}"
    )

    fig.update_layout(
        coloraxis_showscale=False,
        title="Conceptual Five-Fold Group Validation"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Illustrative fold structure. Each participant "
        "belongs to a single validation fold."
    )

# =========================================
# TAB 2 — DISTILLATION RESULTS
# =========================================

with tabs[1]:

    st.header("Knowledge Distillation Performance")

    cols = st.columns(3)

    for col, target in zip(
        cols,
        ["hr", "resp_rr", "spo2"]
    ):

        with col:

            row = results[
                results["Target"] == target
            ].iloc[0]

            comparison = pd.DataFrame({
                "Model": [
                    "Reflective Only",
                    "Distilled Reflective"
                ],

                "MAE": [
                    row["Reflective Only"],
                    row["Distilled Reflective"]
                ]
            })

            fig = px.bar(
                comparison,
                x="Model",
                y="MAE",
                color="Model",
                text_auto=".3f",
                title=TARGET_NAMES[target],
                color_discrete_map={
                    "Reflective Only": "#38BDF8",
                    "Distilled Reflective": "#2DD4BF"
                }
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

    st.subheader("Detailed Experimental Results")

    st.dataframe(
        results[
            [
                "Parameter",
                "Reflective Only",
                "Distilled Reflective",
                "MAE Change",
                "Improvement (%)"
            ]
        ].round(4),

        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        results,
        x="Parameter",
        y="Improvement (%)",
        color="Parameter",
        text_auto=".2f",
        title="Relative Improvement After Distillation"
    )

    fig.add_hline(
        y=0,
        line_dash="dash"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Positive improvement indicates lower MAE. "
        "Negative improvement indicates increased MAE."
    )

# =========================================
# TAB 3 — INTERACTIVE SIMULATION
# =========================================

with tabs[2]:

    st.header("Interactive Teacher–Student Simulator")

    st.info(
        "This is a mathematical demonstration of "
        "target mixing, not live model training."
    )

    parameter = st.selectbox(
        "Select Physiological Parameter",
        list(TARGET_NAMES.values())
    )

    settings = {
        "Heart Rate": (40, 200, 80, 75),
        "Respiratory Rate": (5, 40, 18, 15),
        "SpO2": (75, 100, 97, 95)
    }

    minimum, maximum, actual_default, teacher_default = (
        settings[parameter]
    )

    actual = st.slider(
        "Actual Reference Value",
        minimum,
        maximum,
        actual_default,
        key=f"actual_{parameter}"
    )

    teacher = st.slider(
        "Teacher Prediction",
        minimum,
        maximum,
        teacher_default,
        key=f"teacher_{parameter}"
    )

    teacher_weight = st.slider(
        "Teacher Contribution (%)",
        min_value=0,
        max_value=100,
        value=30,
        step=5
    )

    alpha = teacher_weight / 100

    mixed_target = (
        (1 - alpha) * actual
        + alpha * teacher
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Reference Value",
        f"{actual:.2f}"
    )

    c2.metric(
        "Teacher Prediction",
        f"{teacher:.2f}"
    )

    c3.metric(
        "Mixed Training Target",
        f"{mixed_target:.2f}"
    )

    st.latex(
        rf"y_{{mixed}}="
        rf"{1-alpha:.2f}({actual})"
        rf"+{alpha:.2f}({teacher})"
        rf"={mixed_target:.2f}"
    )

    contributions = pd.DataFrame({
        "Source": [
            "Ground Truth",
            "Teacher Prediction"
        ],
        "Weight": [
            100-teacher_weight,
            teacher_weight
        ]
    })

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            contributions,
            names="Source",
            values="Weight",
            hole=0.5,
            title="Training Target Composition",
            color_discrete_sequence=[
                "#38BDF8",
                "#F59E0B"
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        comparison = pd.DataFrame({
            "Value Type": [
                "Reference",
                "Teacher",
                "Mixed Target"
            ],
            "Value": [
                actual,
                teacher,
                mixed_target
            ]
        })

        fig = px.bar(
            comparison,
            x="Value Type",
            y="Value",
            color="Value Type",
            text_auto=".2f",
            title="Training Target Comparison"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.metric(
        "Mixed Target Deviation from Reference",
        f"{abs(mixed_target-actual):.2f}"
    )

    weights = np.linspace(0, 1, 101)

    simulation = pd.DataFrame({
        "Teacher Weight (%)": weights * 100,

        "Mixed Target": (
            (1 - weights) * actual
            + weights * teacher
        )
    })

    fig = px.line(
        simulation,
        x="Teacher Weight (%)",
        y="Mixed Target",
        title="Effect of Teacher Contribution"
    )

    fig.add_hline(
        y=actual,
        line_dash="dash",
        annotation_text="Ground Truth"
    )

    fig.add_vline(
        x=teacher_weight,
        line_dash="dash"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.warning(
        "Increasing teacher weight can move the "
        "training target away from the reference. "
        "This alone does not establish how a "
        "trained student's test error will change."
    )

# =========================================
# TAB 4 — NEGATIVE TRANSFER
# =========================================

with tabs[3]:

    st.header("Understanding Negative Transfer")

    st.write(
        "Negative transfer occurs when transferred "
        "knowledge reduces the target model's "
        "observed predictive performance."
    )

    error_data = results.copy()

    error_data["Error Increase (%)"] = (
        -error_data["Improvement (%)"]
    )

    fig = px.bar(
        error_data,
        x="Parameter",
        y="Error Increase (%)",
        color="Parameter",
        text_auto=".2f",
        title="MAE Increase After Knowledge Transfer"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Potential Explanations")

    with st.expander(
        "1. Teacher Model Performance",
        expanded=True
    ):

        st.write(
            "The transmissive HR model showed "
            "higher observed MAE than the reflective "
            "HR model. A less reliable teacher may "
            "introduce less useful training targets."
        )

    with st.expander(
        "2. Cross-Geometry Distribution Differences"
    ):

        st.write(
            "Reflective and transmissive signals "
            "may have different amplitude, noise "
            "and motion-related characteristics."
        )

    with st.expander(
        "3. Fixed Teacher Weight"
    ):

        st.write(
            "The evaluated experiment used a fixed "
            "teacher contribution of 30%. Other "
            "weights have not been established "
            "as better by this experiment."
        )

    with st.expander(
        "4. Motion Artifact Sensitivity"
    ):

        st.write(
            "Teacher prediction reliability may "
            "vary with recording quality and motion."
        )

    st.caption(
        "These are possible explanations, "
        "not independently established causes."
    )

    st.subheader("Original Research Visualizations")

    images = sorted([
        path for path in FIGURE_DIR.glob("*.png")
        if any(
            word in path.stem.lower()
            for word in [
                "distill",
                "transfer",
                "teacher",
                "student"
            ]
        )
    ])

    if images:

        selected = st.selectbox(
            "Select Research Figure",
            images,
            format_func=lambda p: (
                p.stem.replace("_", " ").title()
            )
        )

        st.image(
            str(selected),
            use_container_width=True
        )

    else:

        st.caption(
            "No matching saved figures found."
        )

# =========================================
# TAB 5 — FUTURE RESEARCH
# =========================================

with tabs[4]:

    st.header("Future Research Opportunities")

    future = pd.DataFrame({
        "Research Extension": [
            "Quality-Gated Distillation",
            "Adaptive Teacher Weight",
            "Dual-Ring Teacher",
            "Reverse Knowledge Transfer",
            "Motion-Aware Learning",
            "External Cohort Validation",
            "Real-Time Hardware Testing"
        ],

        "Objective": [
            "Use teacher predictions selectively",
            "Adjust teacher contribution",
            "Combine both ring inputs during training",
            "Evaluate reflective-to-transmissive transfer",
            "Account for motion-related reliability",
            "Evaluate broader generalization",
            "Validate live signal processing"
        ],

        "Status": [
            "Proposed",
            "Proposed",
            "Proposed",
            "Proposed",
            "Proposed",
            "Further review required",
            "Not implemented"
        ]
    })

    st.dataframe(
        future,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Research Conclusion")

    st.write(
        "The evaluated transmissive-to-reflective "
        "distillation configuration did not improve "
        "held-out prediction MAE."
    )

    st.write(
        "This finding highlights the importance "
        "of teacher reliability, sensor differences "
        "and transfer strategy when designing "
        "cross-geometry learning systems."
    )

    st.info(
        "The results do not establish that every "
        "possible knowledge-transfer method will fail."
    )

st.divider()

st.caption(
    "HealthRing Research | Knowledge Distillation | "
    "Academic research prototype"
)