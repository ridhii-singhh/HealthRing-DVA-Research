from pathlib import Path
import gc

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from scipy.signal import (
    butter,
    sosfiltfilt,
    find_peaks,
    welch
)

from scipy.stats import skew, kurtosis


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Signal Laboratory",
    page_icon="🔬",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "final"

IR_COLOR = "#38BDF8"
RED_COLOR = "#FB7185"
MOTION_COLOR = "#2DD4BF"


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data(max_entries=1, show_spinner=False)
def load_recording(path):

    return pd.read_pickle(path)


@st.cache_data
def load_metadata():

    return pd.read_pickle(
        DATA_DIR / "healthring_final_dataset.pkl"
    )


def get_signal(row, column):

    if column not in row.index:
        return None

    try:

        values = np.asarray(
            row[column],
            dtype=float
        )

        if values.ndim != 1:
            return None

        if len(values) < 10:
            return None

        if not np.isfinite(values).all():
            return None

        return values

    except (ValueError, TypeError):

        return None


def scalar_value(row, column):

    try:

        value = float(row.get(column, np.nan))

        return value if np.isfinite(value) else np.nan

    except (ValueError, TypeError):

        return np.nan


def format_value(value, unit=""):

    if not np.isfinite(value):
        return "N/A"

    return f"{value:.2f} {unit}".strip()


def time_axis(values, fs):

    return np.arange(len(values)) / fs


def normalize_signal(values):

    sd = np.std(values)

    if sd == 0:
        return np.zeros_like(values)

    return (values - np.mean(values)) / sd


def waveform(values, fs, name, color):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time_axis(values, fs),
            y=values,
            mode="lines",
            name=name,
            line=dict(
                color=color,
                width=1.5
            )
        )
    )

    fig.update_layout(
        title=name,
        xaxis_title="Time (seconds)",
        yaxis_title="Signal Amplitude",
        height=340
    )

    return fig


# ==========================================
# SIGNAL PROCESSING FUNCTIONS
# ==========================================

def bandpass_filter(
    values,
    fs,
    low=0.5,
    high=4.0,
    order=3
):

    if not 0 < low < high < fs / 2:

        raise ValueError(
            "Invalid frequency range for sampling rate."
        )

    sos = butter(
        order,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, values)


def calculate_peaks(
    values,
    fs,
    prominence_factor=0.3,
    min_distance=0.25
):

    if np.std(values) == 0:
        return np.array([], dtype=int)

    peaks, _ = find_peaks(
        values,
        distance=max(
            1, int(fs * min_distance)
        ),
        prominence=(
            prominence_factor * np.std(values)
        )
    )

    return peaks


def spectral_analysis(values, fs, low, high):

    if values is None or np.std(values) == 0:

        return np.nan, np.nan, None, None

    if high >= fs / 2:

        return np.nan, np.nan, None, None

    frequencies, power = welch(
        values,
        fs=fs,
        nperseg=len(values)
    )

    mask = (
        (frequencies >= low)
        & (frequencies <= high)
    )

    if not mask.any() or power.sum() <= 0:

        return np.nan, np.nan, frequencies, power

    band_frequencies = frequencies[mask]
    band_power = power[mask]

    dominant = band_frequencies[
        np.argmax(band_power)
    ]

    concentration = (
        band_power.sum() / power.sum()
    )

    return (
        dominant,
        concentration,
        frequencies,
        power
    )


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_ppg_features(row, channel, fs):

    raw = get_signal(
        row, f"{channel}-raw"
    )

    filtered = get_signal(
        row, f"{channel}-filtered"
    )

    rr_signal = get_signal(
        row, f"{channel}-filtered-rr"
    )

    features = {
        f"{channel}_{name}": np.nan
        for name in [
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
    }

    if raw is not None:

        mean = np.mean(raw)
        std = np.std(raw)

        features.update({

            f"{channel}_mean": mean,

            f"{channel}_std": std,

            f"{channel}_rms":
                np.sqrt(np.mean(raw ** 2)),

            f"{channel}_range":
                np.ptp(raw),

            f"{channel}_iqr":
                np.percentile(raw, 75)
                - np.percentile(raw, 25),

            f"{channel}_skewness":
                skew(raw) if std > 0 else np.nan,

            f"{channel}_kurtosis":
                kurtosis(raw) if std > 0 else np.nan,

            f"{channel}_ac_dc_ratio":
                std / abs(mean)
                if abs(mean) > 1e-12
                else np.nan
        })

    if filtered is not None:

        freq, concentration, _, _ = (
            spectral_analysis(
                filtered,
                fs,
                0.5,
                4.0
            )
        )

        peaks = calculate_peaks(
            filtered,
            fs
        )

        features[
            f"{channel}_dominant_freq"
        ] = freq

        features[
            f"{channel}_spectral_concentration"
        ] = concentration

        features[
            f"{channel}_spectral_hr"
        ] = 60 * freq

        features[
            f"{channel}_peak_count"
        ] = len(peaks)

        if len(peaks) >= 2:

            intervals = np.diff(peaks) / fs

            features[
                f"{channel}_peak_hr"
            ] = 60 / np.median(intervals)

    if rr_signal is not None:

        freq, _, _, _ = spectral_analysis(
            rr_signal,
            fs,
            0.1,
            0.7
        )

        features[
            f"{channel}_resp_freq"
        ] = freq

        features[
            f"{channel}_spectral_rr"
        ] = 60 * freq

    return features


def extract_motion_features(row, fs):

    names = [
        "acc_mean",
        "acc_std",
        "acc_rms",
        "acc_energy",
        "acc_jerk_rms",
        "acc_dominant_freq"
    ]

    features = {
        name: np.nan
        for name in names
    }

    ax = get_signal(row, "ax-raw")
    ay = get_signal(row, "ay-raw")
    az = get_signal(row, "az-raw")

    if any(
        signal is None
        for signal in [ax, ay, az]
    ):

        return features

    if not len(ax) == len(ay) == len(az):

        return features

    acceleration = np.column_stack(
        [ax, ay, az]
    )

    magnitude = np.linalg.norm(
        acceleration,
        axis=1
    )

    dynamic = (
        acceleration
        - acceleration.mean(axis=0)
    )

    dynamic_magnitude = np.linalg.norm(
        dynamic,
        axis=1
    )

    jerk = (
        np.diff(dynamic, axis=0) * fs
    )

    freq, _, _, _ = spectral_analysis(
        magnitude,
        fs,
        0.3,
        4.0
    )

    features.update({

        "acc_mean":
            magnitude.mean(),

        "acc_std":
            magnitude.std(),

        "acc_rms":
            np.sqrt(
                np.mean(dynamic_magnitude ** 2)
            ),

        "acc_energy":
            np.sum(dynamic_magnitude ** 2),

        "acc_jerk_rms":
            np.sqrt(
                np.mean(
                    np.sum(jerk ** 2, axis=1)
                )
            ),

        "acc_dominant_freq":
            freq
    })

    return features


def extract_all_features(row, fs):

    features = {}

    features.update(
        extract_ppg_features(row, "ir", fs)
    )

    features.update(
        extract_ppg_features(row, "red", fs)
    )

    features.update(
        extract_motion_features(row, fs)
    )

    ir = get_signal(row, "ir-raw")
    red = get_signal(row, "red-raw")

    features["red_ir_correlation"] = np.nan
    features["ratio_of_ratios"] = np.nan

    if ir is not None and red is not None:

        if (
            len(ir) == len(red)
            and np.std(ir) > 0
            and np.std(red) > 0
        ):

            features[
                "red_ir_correlation"
            ] = np.corrcoef(ir, red)[0, 1]

        ir_ratio = features["ir_ac_dc_ratio"]
        red_ratio = features["red_ac_dc_ratio"]

        if (
            np.isfinite(ir_ratio)
            and np.isfinite(red_ratio)
            and ir_ratio > 1e-12
        ):

            features[
                "ratio_of_ratios"
            ] = red_ratio / ir_ratio

    return features


# ==========================================
# PAGE HEADER
# ==========================================

st.title("🔬 Signal Processing Laboratory")

st.write(
    "Interactive analysis of actual HealthRing "
    "PPG and accelerometer recordings."
)

st.info(
    "Signals are loaded from recorded dataset files. "
    "This laboratory performs new signal calculations "
    "but does not connect to live wearable hardware."
)

files = sorted(
    RAW_DIR.rglob("*.pkl")
)

if not files:

    st.error(
        "No raw pickle recordings found in data/raw."
    )

    st.stop()

st.sidebar.header("Recording Selection")

selected_file = st.sidebar.selectbox(
    "Select Recording File",
    files,
    format_func=lambda path: path.name
)

with st.spinner("Loading recorded signals..."):

    recordings = load_recording(
        str(selected_file)
    )

if not isinstance(recordings, pd.DataFrame):

    st.error("Unexpected raw recording format.")
    st.stop()

if recordings.empty:

    st.error("The recording file is empty.")
    st.stop()

row_index = st.sidebar.number_input(
    "Recording Window",
    min_value=0,
    max_value=len(recordings) - 1,
    value=0,
    step=1,
    key=f"window_{selected_file.name}"
)

row = recordings.iloc[int(row_index)]

fs = scalar_value(row, "fs")

if not np.isfinite(fs) or fs <= 0:

    st.error("Invalid sampling frequency.")
    st.stop()

channel = st.sidebar.radio(
    "PPG Wavelength",
    ["ir", "red"],
    format_func=lambda x: {
        "ir": "Infrared",
        "red": "Red"
    }[x]
)

color = (
    IR_COLOR
    if channel == "ir"
    else RED_COLOR
)

raw = get_signal(
    row,
    f"{channel}-raw"
)

filtered = get_signal(
    row,
    f"{channel}-filtered"
)

standardized = get_signal(
    row,
    f"{channel}-standardized"
)

rr_signal = get_signal(
    row,
    f"{channel}-filtered-rr"
)

reference_hr = scalar_value(row, "hr")

reference_rr = scalar_value(
    row, "resp_rr"
)

reference_spo2 = scalar_value(
    row, "spo2"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Sampling Frequency",
    f"{fs:.2f} Hz"
)

c2.metric(
    "Signal Samples",
    len(raw) if raw is not None else "N/A"
)

c3.metric(
    "Reference HR",
    format_value(reference_hr, "BPM")
)

c4.metric(
    "Reference SpO2",
    format_value(reference_spo2, "%")
)

st.caption(
    f"File: {selected_file.name} | "
    f"Window: {row_index} | "
    f"Available windows: {len(recordings)}"
)

tabs = st.tabs([
    "Signal Overview",
    "Signal Processing",
    "Peak Detection",
    "Frequency Analysis",
    "Motion Analysis",
    "Feature Extraction",
    "Ring Comparison"
])


# ==========================================
# TAB 1 — SIGNAL OVERVIEW
# ==========================================

with tabs[0]:

    st.header("Recording Information")

    details = pd.DataFrame({

        "Parameter": [
            "Recording ID",
            "Experiment",
            "Activity",
            "Start",
            "End",
            "Sampling Frequency",
            "Signal Samples",
            "Reference HR",
            "Reference RR",
            "Reference SpO2"
        ],

        "Value": [
            str(row.get("id", "Unknown")),
            str(row.get("Experiment", "Unknown")),
            str(row.get("Label", "Unknown")),
            str(row.get("start", "Unavailable")),
            str(row.get("end", "Unavailable")),
            format_value(fs, "Hz"),
            str(len(raw)) if raw is not None else "N/A",
            format_value(reference_hr, "BPM"),
            format_value(reference_rr, "breaths/min"),
            format_value(reference_spo2, "%")
        ]
    })

    st.dataframe(
        details,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Available Sensor Channels")

    channels = []

    for name in [
        "ir-raw",
        "red-raw",
        "ax-raw",
        "ay-raw",
        "az-raw",
        "bvp",
        "resp"
    ]:

        signal = get_signal(row, name)

        channels.append({

            "Signal": name,

            "Samples":
                len(signal)
                if signal is not None else 0,

            "Status":
                "Available"
                if signal is not None
                else "Unavailable or invalid"
        })

    st.dataframe(
        pd.DataFrame(channels),
        hide_index=True,
        use_container_width=True
    )

    if raw is not None:

        st.plotly_chart(
            waveform(
                raw,
                fs,
                "Original PPG Waveform",
                color
            ),
            use_container_width=True
        )


# ==========================================
# TAB 2 — SIGNAL PROCESSING
# ==========================================

with tabs[1]:

    st.header("PPG Signal Processing")

    for name, signal in [
        ("Raw Signal", raw),
        ("Dataset Standardized Signal", standardized),
        ("Dataset Filtered Signal", filtered)
    ]:

        if signal is not None:

            st.plotly_chart(
                waveform(
                    signal,
                    fs,
                    name,
                    color
                ),
                use_container_width=True
            )

    st.subheader("Interactive Bandpass Filter")

    upper_limit = min(
        5.0,
        fs / 2 - 0.05
    )

    if raw is None or upper_limit <= 0.5:

        st.warning(
            "Signal or sampling frequency is unsuitable."
        )

    else:

        low, high = st.slider(
            "Frequency Passband (Hz)",
            min_value=0.1,
            max_value=float(upper_limit),
            value=(
                0.5,
                min(4.0, float(upper_limit))
            ),
            step=0.1
        )

        order = st.slider(
            "Butterworth Filter Order",
            min_value=1,
            max_value=5,
            value=3
        )

        try:

            custom_filtered = bandpass_filter(
                raw,
                fs,
                low,
                high,
                order
            )

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=time_axis(raw, fs),
                    y=normalize_signal(raw),
                    name="Raw (Z-score)",
                    line=dict(color=IR_COLOR)
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=time_axis(custom_filtered, fs),
                    y=normalize_signal(custom_filtered),
                    name="Custom Filtered (Z-score)",
                    line=dict(color=MOTION_COLOR)
                )
            )

            fig.update_layout(
                title="Interactive Filter Comparison",
                xaxis_title="Time (seconds)",
                yaxis_title="Standardized Amplitude",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Signals are standardized for visual "
                "comparison. This does not measure "
                "absolute amplitude preservation."
            )

        except ValueError as error:

            st.warning(str(error))

    st.info(
        "The custom zero-phase filter is an offline "
        "experiment. A live system would require "
        "causal filtering or buffered processing."
    )


# ==========================================
# TAB 3 — PEAK DETECTION
# ==========================================

with tabs[2]:

    st.header("Heartbeat Peak Detection")

    if filtered is None:

        st.warning("Filtered signal unavailable.")

    else:

        prominence = st.slider(
            "Peak Prominence Factor",
            min_value=0.1,
            max_value=2.0,
            value=0.3,
            step=0.1
        )

        distance = st.slider(
            "Minimum Peak Separation (seconds)",
            min_value=0.20,
            max_value=0.80,
            value=0.25,
            step=0.05
        )

        peaks = calculate_peaks(
            filtered,
            fs,
            prominence,
            distance
        )

        t = time_axis(filtered, fs)

        peak_hr = np.nan

        if len(peaks) >= 2:

            intervals = np.diff(peaks) / fs

            peak_hr = (
                60 / np.median(intervals)
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Detected Peaks",
            len(peaks)
        )

        c2.metric(
            "Peak-Based HR",
            format_value(peak_hr, "BPM")
        )

        c3.metric(
            "Reference HR",
            format_value(reference_hr, "BPM")
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=t,
                y=filtered,
                mode="lines",
                name="Filtered PPG",
                line=dict(color=color)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t[peaks],
                y=filtered[peaks],
                mode="markers",
                name="Detected Peaks",
                marker=dict(
                    color="#FBBF24",
                    size=9
                )
            )
        )

        fig.update_layout(
            title="Detected PPG Peaks",
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if (
            np.isfinite(peak_hr)
            and np.isfinite(reference_hr)
        ):

            st.metric(
                "Absolute HR Estimation Error",
                format_value(
                    abs(peak_hr - reference_hr),
                    "BPM"
                )
            )

        if len(peaks) >= 2:

            interval_data = pd.DataFrame({
                "Interval": np.arange(
                    1, len(peaks)
                ),

                "Duration (seconds)":
                    np.diff(peaks) / fs
            })

            fig = px.line(
                interval_data,
                x="Interval",
                y="Duration (seconds)",
                markers=True,
                title="Inter-Peak Intervals"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.caption(
            "Detected waveform peaks may include "
            "motion artifacts. They are not "
            "independently validated heartbeats."
        )


# ==========================================
# TAB 4 — FREQUENCY ANALYSIS
# ==========================================

with tabs[3]:

    st.header("Frequency Domain Analysis")

    mode = st.radio(
        "Select Physiological Frequency Band",
        ["Heart Rate", "Respiratory Rate"],
        horizontal=True
    )

    if mode == "Heart Rate":

        signal = filtered
        low, high = 0.5, 4.0
        reference = reference_hr
        unit = "BPM"

    else:

        signal = rr_signal
        low, high = 0.1, 0.7
        reference = reference_rr
        unit = "breaths/min"

    freq, concentration, frequencies, power = (
        spectral_analysis(
            signal,
            fs,
            low,
            high
        )
    )

    if frequencies is None:

        st.warning(
            "Frequency analysis is unavailable "
            "for this recording."
        )

    else:

        estimate = freq * 60

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Dominant Frequency",
            format_value(freq, "Hz")
        )

        c2.metric(
            "Spectral Estimate",
            format_value(estimate, unit)
        )

        c3.metric(
            "Reference",
            format_value(reference, unit)
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=frequencies,
                y=power,
                mode="lines",
                name="Power Spectral Density",
                line=dict(color=color)
            )
        )

        fig.add_vrect(
            x0=low,
            x1=high,
            fillcolor="#38BDF8",
            opacity=0.15,
            line_width=0,
            annotation_text="Analysis Band"
        )

        if np.isfinite(freq):

            fig.add_vline(
                x=freq,
                line_dash="dash",
                line_color="#FBBF24",
                annotation_text="Dominant Frequency"
            )

        fig.update_layout(
            title="Welch Power Spectral Density",
            xaxis_title="Frequency (Hz)",
            yaxis_title="Power Spectral Density",
            height=450
        )

        fig.update_xaxes(
            range=[
                0,
                min(fs / 2, high * 1.5)
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.metric(
            "Band Power Concentration",
            format_value(
                concentration * 100,
                "%"
            )
        )

        if (
            np.isfinite(estimate)
            and np.isfinite(reference)
        ):

            st.metric(
                "Absolute Estimation Error",
                format_value(
                    abs(estimate - reference),
                    unit
                )
            )

        st.latex(
            r"Rate=60\times f_{dominant}"
        )

        st.caption(
            "A dominant spectral frequency "
            "is a candidate physiological rate, "
            "not a guaranteed correct measurement."
        )


# ==========================================
# TAB 5 — MOTION ANALYSIS
# ==========================================

with tabs[4]:

    st.header("Accelerometer and Motion Analysis")

    ax = get_signal(row, "ax-raw")
    ay = get_signal(row, "ay-raw")
    az = get_signal(row, "az-raw")

    if (
        any(v is None for v in [ax, ay, az])
        or not len(ax) == len(ay) == len(az)
    ):

        st.warning(
            "Valid synchronized acceleration "
            "channels are unavailable."
        )

    else:

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            subplot_titles=[
                "X-axis Acceleration",
                "Y-axis Acceleration",
                "Z-axis Acceleration"
            ]
        )

        for index, (name, values, line_color) in enumerate([
            ("X", ax, IR_COLOR),
            ("Y", ay, RED_COLOR),
            ("Z", az, MOTION_COLOR)
        ]):

            fig.add_trace(
                go.Scatter(
                    x=time_axis(values, fs),
                    y=values,
                    name=name,
                    line=dict(color=line_color)
                ),
                row=index + 1,
                col=1
            )

        fig.update_layout(
            height=650,
            title="Three-Axis Accelerometer Signals"
        )

        fig.update_xaxes(
            title_text="Time (seconds)",
            row=3,
            col=1
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        magnitude = np.sqrt(
            ax ** 2 + ay ** 2 + az ** 2
        )

        st.plotly_chart(
            waveform(
                magnitude,
                fs,
                "Acceleration Magnitude",
                MOTION_COLOR
            ),
            use_container_width=True
        )

        motion_features = extract_motion_features(
            row,
            fs
        )

        relative_motion = np.nan

        if motion_features["acc_mean"] > 0:

            relative_motion = (
                motion_features["acc_rms"]
                / motion_features["acc_mean"]
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Acceleration RMS",
            format_value(
                motion_features["acc_rms"]
            )
        )

        c2.metric(
            "Relative Motion",
            f"{relative_motion:.6f}"
        )

        c3.metric(
            "Jerk RMS",
            format_value(
                motion_features["acc_jerk_rms"]
            )
        )

        st.dataframe(
            pd.DataFrame({
                "Feature": list(motion_features),
                "Value": list(
                    motion_features.values()
                )
            }),
            hide_index=True,
            use_container_width=True
        )

        st.latex(
            r"a_{magnitude}="
            r"\sqrt{a_x^2+a_y^2+a_z^2}"
        )

        st.caption(
            "Acceleration is displayed in recorded "
            "sensor units. Physical calibration "
            "has not been independently verified."
        )


# ==========================================
# TAB 6 — FEATURE EXTRACTION
# ==========================================

with tabs[5]:

    st.header("Individual Window Feature Extraction")

    st.write(
        "Calculate physiological features directly "
        "from the currently selected recording."
    )

    if st.button(
        "Extract 38 Features",
        key="extract_window_features"
    ):

        with st.spinner("Extracting signal features..."):

            extracted = extract_all_features(
                row,
                fs
            )

            st.session_state["signal_features"] = {
                "file": selected_file.name,
                "window": int(row_index),
                "values": extracted
            }

    saved = st.session_state.get(
        "signal_features"
    )

    if (
        saved is not None
        and saved["file"] == selected_file.name
        and saved["window"] == int(row_index)
    ):

        extracted = saved["values"]

        result = pd.DataFrame({

            "Feature": list(extracted),

            "Value": list(
                extracted.values()
            )
        })

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Calculated Features",
            len(result)
        )

        c2.metric(
            "Valid Values",
            result["Value"].notna().sum()
        )

        c3.metric(
            "Missing Values",
            result["Value"].isna().sum()
        )

        st.dataframe(
            result,
            hide_index=True,
            use_container_width=True
        )

        metadata = load_metadata()

        record_id = (
            f"{selected_file.name}_{int(row_index)}"
        )

        existing = metadata[
            metadata["record_id"] == record_id
        ]

        if not existing.empty:

            st.subheader(
                "Comparison with Notebook Features"
            )

            comparison = []

            for name, value in extracted.items():

                if name in existing.columns:

                    previous = pd.to_numeric(
                        existing.iloc[0][name],
                        errors="coerce"
                    )

                    comparison.append({
                        "Feature": name,
                        "Current Calculation": value,
                        "Notebook Value": previous,
                        "Absolute Difference":
                            abs(value - previous)
                    })

            comparison_df = pd.DataFrame(
                comparison
            )

            st.dataframe(
                comparison_df,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Compare these values to verify "
                "feature-extraction consistency "
                "before enabling model inference."
            )

        else:

            st.info(
                "This recording is not part of "
                "the final selected research dataset."
            )

        st.download_button(
            "Download Extracted Features",
            data=result.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="window_features.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Click Extract 38 Features to process "
            "the selected recording window."
        )


# ==========================================
# TAB 7 — SYNCHRONIZED RING COMPARISON
# ==========================================

with tabs[6]:

    st.header("Synchronized Ring Comparison")

    st.write(
        "Compare recordings previously matched "
        "using temporal overlap."
    )

    metadata = load_metadata()

    record_id = (
        f"{selected_file.name}_{int(row_index)}"
    )

    current_metadata = metadata[
        metadata["record_id"] == record_id
    ]

    if current_metadata.empty:

        st.warning(
            "Selected window is not available "
            "in the final paired dataset."
        )

    else:

        current_metadata = current_metadata.iloc[0]

        pair_id = current_metadata.get(
            "pair_id"
        )

        if pd.isna(pair_id):

            st.info(
                "This recording has no synchronized "
                "second-ring partner."
            )

        else:

            partners = metadata[
                (metadata["pair_id"] == pair_id)
                & (metadata["record_id"] != record_id)
            ]

            if partners.empty:

                st.warning(
                    "Paired recording not found."
                )

            else:

                partner_id = str(
                    partners.iloc[0]["record_id"]
                )

                partner_filename, partner_index = (
                    partner_id.rsplit("_", 1)
                )

                partner_paths = list(
                    RAW_DIR.rglob(partner_filename)
                )

                st.metric(
                    "Synchronized Pair",
                    str(pair_id)
                )

                st.write(
                    "Partner recording:",
                    partner_id
                )

                if not partner_paths:

                    st.warning(
                        "The partner raw file has "
                        "not been transferred."
                    )

                elif raw is None:

                    st.warning(
                        "Current PPG signal is invalid."
                    )

                elif st.button(
                    "Load Synchronized Partner"
                ):

                    with st.spinner(
                        "Loading paired recording..."
                    ):

                        # Load partner temporarily.
                        # Do not cache additional raw files.

                        partner_data = pd.read_pickle(
                            partner_paths[0]
                        )

                        partner_row = (
                            partner_data.iloc[
                                int(partner_index)
                            ]
                        )

                        partner_signal = get_signal(
                            partner_row,
                            f"{channel}-raw"
                        )

                        partner_fs = scalar_value(
                            partner_row,
                            "fs"
                        )

                        if (
                            partner_signal is not None
                            and np.isfinite(partner_fs)
                            and partner_fs > 0
                        ):

                            partner_signal = (
                                partner_signal.copy()
                            )

                            del partner_row
                            del partner_data

                            gc.collect()

                            fig = go.Figure()

                            fig.add_trace(
                                go.Scatter(
                                    x=time_axis(raw, fs),

                                    y=normalize_signal(raw),

                                    name=selected_file.name,

                                    line=dict(
                                        color=IR_COLOR
                                    )
                                )
                            )

                            fig.add_trace(
                                go.Scatter(
                                    x=time_axis(
                                        partner_signal,
                                        partner_fs
                                    ),

                                    y=normalize_signal(
                                        partner_signal
                                    ),

                                    name=partner_filename,

                                    line=dict(
                                        color="#F59E0B"
                                    )
                                )
                            )

                            fig.update_layout(
                                title="Paired PPG Waveforms",
                                xaxis_title=(
                                    "Time relative to "
                                    "each window start (s)"
                                ),
                                yaxis_title=(
                                    "Standardized Amplitude"
                                ),
                                height=500
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                            st.caption(
                                "Windows are matched "
                                "by temporal overlap. "
                                "They are plotted from "
                                "their individual starts, "
                                "not sample-level aligned."
                            )

                        else:

                            st.warning(
                                "Partner signal or "
                                "sampling rate is invalid."
                            )

                            del partner_row
                            del partner_data

                            gc.collect()

st.divider()

st.caption(
    "HealthRing Research | "
    "Signal Processing Laboratory | "
    "Academic research prototype"
)