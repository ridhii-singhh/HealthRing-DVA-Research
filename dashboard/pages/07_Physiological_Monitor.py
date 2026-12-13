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
    page_title="Physiological Monitor",
    page_icon="💓",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

TABLE_DIR = ROOT / "outputs" / "tables"

TARGET_NAMES = {
    "hr": "Heart Rate",
    "resp_rr": "Respiratory Rate",
    "spo2": "SpO2"
}

UNITS = {
    "hr": "BPM",
    "resp_rr": "breaths/min",
    "spo2": "%"
}

# =========================================
# LOAD ACTUAL SAVED PREDICTIONS
# =========================================

@st.cache_data
def load_predictions():

    df = pd.read_csv(
        TABLE_DIR / "72_model_predictions.csv",
        dtype={"participant_id": str}
    )

    df["participant_id"] = (
        df["participant_id"].str.zfill(5)
    )

    for col in ["Actual", "Predicted"]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=["Actual", "Predicted"]
    )

    finite = np.isfinite(
        df[["Actual", "Predicted"]]
        .to_numpy()
    ).all(axis=1)

    df = df.loc[finite].copy()

    df["Absolute_Error"] = (
        df["Actual"] - df["Predicted"]
    ).abs()

    return df


@st.cache_data
def load_external_results():

    path = (
        TABLE_DIR
        / "75_external_treadmill_results.csv"
    )

    if path.exists():
        return pd.read_csv(path)

    return None


predictions = load_predictions()

# =========================================
# PAGE HEADER
# =========================================

st.title("💓 HealthRing Physiological Monitor")

st.write(
    "Interactive playback of previously generated "
    "physiological predictions from HealthRing recordings."
)

st.info(
    "Recorded prediction replay — not connected "
    "to a live wearable device. Predictions were "
    "generated during the original research experiments."
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Available Prediction Records",
    f"{len(predictions):,}"
)

c2.metric(
    "Available Participants",
    predictions["participant_id"].nunique()
)

c3.metric(
    "Monitoring Mode",
    "Offline Replay"
)

tabs = st.tabs([
    "Physiological Monitor",
    "Prediction Analysis",
    "External Generalization",
    "System Architecture"
])

# =========================================
# TAB 1 — MONITORING
# =========================================

with tabs[0]:

    st.header("Interactive Physiological Monitoring")

    left, right = st.columns(2)

    with left:

        target_name = st.selectbox(
            "Physiological Parameter",
            list(TARGET_NAMES.values())
        )

        target = next(
            key for key, value in TARGET_NAMES.items()
            if value == target_name
        )

    filtered = predictions[
        predictions["Target"] == target
    ].copy()

    with right:

        geometry = st.selectbox(
            "Ring Geometry",
            sorted(filtered["Geometry"].unique())
        )

    filtered = filtered[
        filtered["Geometry"] == geometry
    ]

    left, right = st.columns(2)

    with left:

        models = sorted(
            filtered["Model"].unique()
        )

        default_model = (
            models.index("Random Forest")
            if "Random Forest" in models else 0
        )

        model = st.selectbox(
            "Prediction Model",
            models,
            index=default_model
        )

    filtered = filtered[
        filtered["Model"] == model
    ]

    with right:

        feature_set = st.selectbox(
            "Feature Representation",
            sorted(
                filtered["Feature_Set"].unique()
            )
        )

    filtered = filtered[
        filtered["Feature_Set"] == feature_set
    ]

    participant = st.selectbox(
        "Select Participant",
        sorted(
            filtered["participant_id"].unique()
        )
    )

    replay = filtered[
        filtered["participant_id"] == participant
    ].copy()

    # Sort recordings by source file and row number.
    # This is recording order, not verified wall-clock time.

    replay["Source_File"] = (
        replay["record_id"]
        .astype(str)
        .str.rsplit("_", n=1)
        .str[0]
    )

    replay["Source_Row"] = pd.to_numeric(
        replay["record_id"]
        .astype(str)
        .str.rsplit("_", n=1)
        .str[-1],
        errors="coerce"
    )

    replay = replay.sort_values(
        ["Source_File", "Source_Row"],
        kind="stable"
    ).reset_index(drop=True)

    replay["Window"] = (
        np.arange(len(replay)) + 1
    )

    total = len(replay)

    if total == 0:

        st.warning(
            "No prediction records available."
        )

        st.stop()

    st.caption(
        f"Selected participant: {participant} | "
        f"{total} available prediction windows"
    )

    # =====================================
    # PLAYBACK STATE
    # =====================================

    selection_key = (
        target,
        geometry,
        model,
        feature_set,
        participant
    )

    if (
        st.session_state.get("monitor_selection")
        != selection_key
    ):

        st.session_state.monitor_selection = (
            selection_key
        )

        st.session_state.monitor_position = 0
        st.session_state.monitor_playing = False

    interval = st.select_slider(
        "Playback Interval",
        options=[0.5, 1.0, 2.0, 3.0, 5.0],
        value=1.0,
        format_func=lambda x: f"{x} seconds"
    )

    st.caption(
        "Playback speed is simulated and does not "
        "represent the original sensor sampling rate."
    )

    # =====================================
    # PLAYBACK CONTROLS
    # =====================================

    @st.fragment(run_every=interval)
    def monitoring_panel():

        st.subheader("Monitoring Controls")

        b1, b2, b3, b4 = st.columns(4)

        if b1.button(
            "▶ Play",
            use_container_width=True
        ):

            if (
                st.session_state.monitor_position
                >= total - 1
            ):
                st.session_state.monitor_position = 0

            st.session_state.monitor_playing = True

        if b2.button(
            "⏸ Pause",
            use_container_width=True
        ):

            st.session_state.monitor_playing = False

        if b3.button(
            "⏭ Next",
            use_container_width=True
        ):

            st.session_state.monitor_playing = False

            st.session_state.monitor_position = min(
                st.session_state.monitor_position + 1,
                total - 1
            )

        if b4.button(
            "🔄 Reset",
            use_container_width=True
        ):

            st.session_state.monitor_playing = False
            st.session_state.monitor_position = 0

        position = st.session_state.monitor_position

        current = replay.iloc[position]

        history = replay.iloc[
            :position + 1
        ].copy()

        unit = UNITS[target]

        status = (
            "Playing"
            if st.session_state.monitor_playing
            else "Paused"
        )

        st.write(f"**Playback status:** {status}")

        st.progress(
            (position + 1) / total,
            text=(
                f"Recording {position + 1} "
                f"of {total}"
            )
        )

        # =================================
        # CURRENT PHYSIOLOGICAL VALUES
        # =================================

        st.subheader("Current Physiological Window")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            f"Reference {target_name}",
            f"{current['Actual']:.2f} {unit}"
        )

        c2.metric(
            f"Predicted {target_name}",
            f"{current['Predicted']:.2f} {unit}"
        )

        error_unit = (
            "pp" if target == "spo2" else unit
        )

        c3.metric(
            "Absolute Prediction Error",
            f"{current['Absolute_Error']:.2f} "
            f"{error_unit}"
        )

        # =================================
        # PREDICTION TREND GRAPH
        # =================================

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=history["Window"],
                y=history["Actual"],
                mode="lines+markers",
                name="Reference",
                line=dict(
                    color="#38BDF8",
                    width=3
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=history["Window"],
                y=history["Predicted"],
                mode="lines+markers",
                name="Prediction",
                line=dict(
                    color="#2DD4BF",
                    width=3
                )
            )
        )

        fig.update_layout(
            title="Reference vs Model Prediction",
            xaxis_title="Recording Sequence",
            yaxis_title=f"{target_name} ({unit})",
            height=420,
            template="plotly_dark"
        )

        fig.update_xaxes(
            range=[0.5, total + 0.5]
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="monitor_trend"
        )

        # =================================
        # RUNNING PERFORMANCE METRICS
        # =================================

        residuals = (
            history["Predicted"]
            - history["Actual"]
        )

        mae = np.mean(
            np.abs(residuals)
        )

        rmse = np.sqrt(
            np.mean(residuals ** 2)
        )

        bias = residuals.mean()

        st.subheader("Running Prediction Performance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Running MAE",
            f"{mae:.3f}"
        )

        c2.metric(
            "Running RMSE",
            f"{rmse:.3f}"
        )

        c3.metric(
            "Running Bias",
            f"{bias:.3f}"
        )

        c4.metric(
            "Windows Replayed",
            position + 1
        )

        fig = px.bar(
            history,
            x="Window",
            y="Absolute_Error",
            title="Window-wise Prediction Error",
            color_discrete_sequence=["#F59E0B"]
        )

        fig.update_layout(
            height=320,
            yaxis_title=f"Absolute Error ({error_unit})"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="monitor_errors"
        )

        with st.expander("Current Recording Details"):

            st.dataframe(
                current[[
                    "record_id",
                    "pair_id",
                    "participant_id",
                    "Target",
                    "Geometry",
                    "Model",
                    "Feature_Set",
                    "Actual",
                    "Predicted",
                    "Absolute_Error"
                ]].astype(str).to_frame("Value"),
                use_container_width=True
            )

        # Advance one window on the next fragment run.

        if st.session_state.monitor_playing:

            if position < total - 1:

                st.session_state.monitor_position = (
                    position + 1
                )

            else:

                st.session_state.monitor_playing = False

                st.success("Playback completed.")

    monitoring_panel()

    st.divider()

    st.download_button(
        "Download Selected Prediction Records",
        data=replay.drop(
            columns=["Source_File", "Source_Row"]
        ).to_csv(index=False).encode("utf-8"),
        file_name=(
            f"healthring_{participant}_{target}.csv"
        ),
        mime="text/csv"
    )

# =========================================
# TAB 2 — PREDICTION ANALYSIS
# =========================================

with tabs[1]:

    st.header("Detailed Prediction Analysis")

    st.caption(
        "Uses the model and participant selected "
        "in the Physiological Monitor tab."
    )

    errors = (
        replay["Predicted"]
        - replay["Actual"]
    )

    analysis = replay.copy()

    analysis["Residual"] = errors

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            analysis,
            x="Actual",
            y="Predicted",
            hover_data=["record_id"],
            title="Actual vs Predicted Values"
        )

        low = min(
            analysis["Actual"].min(),
            analysis["Predicted"].min()
        )

        high = max(
            analysis["Actual"].max(),
            analysis["Predicted"].max()
        )

        fig.add_trace(
            go.Scatter(
                x=[low, high],
                y=[low, high],
                mode="lines",
                name="Perfect Prediction",
                line=dict(
                    dash="dash",
                    color="#F59E0B"
                )
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.histogram(
            analysis,
            x="Residual",
            nbins=30,
            title="Prediction Residual Distribution"
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="#F59E0B"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Bland–Altman Agreement Analysis")

    analysis["Mean_Measurement"] = (
        analysis["Actual"]
        + analysis["Predicted"]
    ) / 2

    bias = analysis["Residual"].mean()

    sd = analysis["Residual"].std(ddof=1)

    fig = px.scatter(
        analysis,
        x="Mean_Measurement",
        y="Residual",
        title="Bland–Altman Plot"
    )

    fig.add_hline(
        y=bias,
        line_color="#38BDF8",
        annotation_text="Mean Bias"
    )

    if len(analysis) > 1 and np.isfinite(sd):

        upper = bias + 1.96 * sd
        lower = bias - 1.96 * sd

        fig.add_hline(
            y=upper,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text="Upper Agreement Limit"
        )

        fig.add_hline(
            y=lower,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text="Lower Agreement Limit"
        )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Agreement limits are descriptive for the "
        "selected participant's recording windows, "
        "not population-level clinical validation."
    )

    st.subheader("Prediction Records")

    st.dataframe(
        analysis[[
            "Window",
            "Actual",
            "Predicted",
            "Absolute_Error",
            "Residual"
        ]].round(4),
        hide_index=True,
        use_container_width=True
    )

# =========================================
# TAB 3 — EXTERNAL GENERALIZATION
# =========================================

with tabs[2]:

    st.header("External Treadmill Evaluation")

    external = load_external_results()

    if external is None:

        st.warning(
            "External evaluation table not found."
        )

    else:

        st.write(
            "Models trained using Health and Daily "
            "recordings were evaluated on the "
            "separate treadmill cohort."
        )

        external_target = st.selectbox(
            "External Evaluation Target",
            ["hr", "resp_rr"],
            format_func=lambda x: TARGET_NAMES[x]
        )

        selected = external[
            external["Target"] == external_target
        ].copy()

        for col in ["MAE", "RMSE", "R2"]:

            selected[col] = pd.to_numeric(
                selected[col],
                errors="coerce"
            )

        metric = st.radio(
            "External Evaluation Metric",
            ["MAE", "RMSE", "R2"],
            horizontal=True
        )

        fig = px.bar(
            selected,
            x="Model",
            y=metric,
            color="Model",
            text_auto=".3f",
            title=(
                f"External Treadmill — "
                f"{TARGET_NAMES[external_target]}"
            )
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            selected.round(4),
            hide_index=True,
            use_container_width=True
        )

        st.warning(
            "External evaluation showed negative R2 "
            "values, indicating weak generalization "
            "under treadmill conditions."
        )

        st.info(
            "Distilled respiratory-rate estimation "
            "showed lower external MAE than the "
            "reflective-only model, despite weak "
            "overall predictive performance."
        )

        st.caption(
            "SpO2 is not evaluated because the "
            "treadmill cohort does not contain "
            "SpO2 reference measurements."
        )

# =========================================
# TAB 4 — SYSTEM ARCHITECTURE
# =========================================

with tabs[3]:

    st.header("Monitoring System Architecture")

    st.graphviz_chart("""
    digraph Monitoring {

        rankdir=TB;

        node [
            shape=box,
            style="rounded,filled",
            fontcolor="white",
            color="#334155",
            fillcolor="#172235"
        ];

        A [label="HealthRing Dataset"];
        B [label="Signal Cleaning"];
        C [label="Feature Extraction"];
        D [label="Trained Regression Models"];
        E [label="Saved Prediction CSV"];
        F [label="Streamlit Replay Engine"];
        G [label="Physiological Dashboard",
           fillcolor="#0369A1"];

        A -> B;
        B -> C;
        C -> D;
        D -> E;
        E -> F;
        F -> G;
    }
    """)

    status = pd.DataFrame({

        "Component": [
            "Dataset Processing",
            "Feature Engineering",
            "Regression Evaluation",
            "Prediction Export",
            "Recorded Prediction Replay",
            "Raw Signal Visualization",
            "New Model Inference",
            "Live Wearable Connection"
        ],

        "Status": [
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Implemented - testing required",
            "Raw files required",
            "Exported models required",
            "Future extension"
        ]
    })

    st.dataframe(
        status,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Current System Limitations")

    st.markdown("""
    - This application replays recorded predictions.
    - Playback is not a continuous physiological timeline.
    - No fresh Random Forest inference is performed.
    - Raw PPG waveforms are not currently available.
    - External generalization remains limited.
    - The system is not clinically validated.
    """)

st.divider()

st.caption(
    "HealthRing Research | Physiological Monitoring "
    "Simulator | Academic research prototype"
)