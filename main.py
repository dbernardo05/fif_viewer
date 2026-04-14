from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import mne
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html

NEONATAL_BIPOLAR_MONTAGE = [
    ("Fp1-C3", "Fp1", "C3"),
    ("C3-O1", "C3", "O1"),
    ("Fp2-C4", "Fp2", "C4"),
    ("C4-O2", "C4", "O2"),
    ("Fp1-T3", "Fp1", "T3"),
    ("T3-O1", "T3", "O1"),
    ("Fp2-T4", "Fp2", "T4"),
    ("T4-O2", "T4", "O2"),
    ("T3-C3", "T3", "C3"),
    ("C3-Cz", "C3", "Cz"),
    ("Cz-C4", "Cz", "C4"),
    ("C4-T4", "C4", "T4"),
]

CHANNEL_ALIASES = {
    "T3": ("T3", "T7"),
    "T4": ("T4", "T8"),
}

DEFAULT_DATA_ROOT = Path(
    "/media/miles/SWAP SPACE/neoSPQR_eegUCSF_preproc/data/fif_raw_sz"
)
DATA_ROOT = Path(os.environ.get("HEAL_FIF_ROOT", DEFAULT_DATA_ROOT))
WINDOW_OPTIONS = (5, 10, 30, 60)
MAX_PLOT_POINTS = 2_500
NOTCH_FREQUENCY_HZ = 60.0

CARD_STYLE = {
    "backgroundColor": "#ffffff",
    "border": "1px solid #d7e3df",
    "borderRadius": "16px",
    "boxShadow": "0 10px 30px rgba(7, 50, 45, 0.08)",
    "padding": "18px",
}


def scan_dataset(root: Path = DATA_ROOT) -> dict[str, tuple[str, ...]]:
    if not root.exists():
        return {}

    subject_map: dict[str, tuple[str, ...]] = {}
    for subject_dir in sorted(root.iterdir(), key=lambda path: path.name):
        if not subject_dir.is_dir():
            continue

        fif_files = tuple(
            str(path)
            for path in sorted(subject_dir.glob("*.fif"), key=lambda path: path.name)
            if not path.name.startswith("._")
        )
        if fif_files:
            subject_map[subject_dir.name] = fif_files

    return subject_map


def first_selection(subject_map: dict[str, tuple[str, ...]]) -> tuple[str | None, str | None]:
    if not subject_map:
        return None, None

    subject = next(iter(subject_map))
    return subject, subject_map[subject][0]


def file_options(file_paths: tuple[str, ...]) -> list[dict[str, str]]:
    options: list[dict[str, str]] = []
    for path in file_paths:
        file_name = Path(path).name
        seizure_count = len(load_seizure_intervals(path))
        if seizure_count:
            label = f"{file_name} [SZ x{seizure_count}]"
        else:
            label = file_name
        options.append({"label": label, "value": path})
    return options


def empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template="plotly_white",
        height=520,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 16, "color": "#37554f"},
            }
        ],
    )
    return figure


def format_frequency(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.1f} Hz"


def format_duration(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    if minutes >= 1:
        return f"{int(minutes)}m {remainder:04.1f}s"
    return f"{seconds:.1f}s"


def format_slider_seconds(seconds: float) -> str:
    total_seconds = int(round(seconds))
    if seconds >= 60:
        minutes, remainder = divmod(total_seconds, 60)
        return f"{minutes}m {remainder:02d}s"
    return f"{total_seconds}s"


def resolve_channel_name(requested_name: str, available_channels: set[str]) -> str | None:
    for candidate in CHANNEL_ALIASES.get(requested_name, (requested_name,)):
        if candidate in available_channels:
            return candidate
    return None


@lru_cache(maxsize=128)
def load_recording_metadata(file_path: str) -> dict[str, Any]:
    raw = mne.io.read_raw_fif(file_path, preload=False, verbose="ERROR")
    eeg_picks = tuple(int(index) for index in mne.pick_types(raw.info, eeg=True, exclude=[]))
    channel_index = {channel_name: index for index, channel_name in enumerate(raw.ch_names)}
    available_channels = set(channel_index)
    montage_pairs: list[dict[str, Any]] = []
    missing_pairs: list[str] = []
    channel_aliases_used: set[str] = set()

    for bipolar_name, anode_name, cathode_name in NEONATAL_BIPOLAR_MONTAGE:
        resolved_anode = resolve_channel_name(anode_name, available_channels)
        resolved_cathode = resolve_channel_name(cathode_name, available_channels)

        if not resolved_anode or not resolved_cathode:
            missing_pairs.append(bipolar_name)
            continue

        if resolved_anode != anode_name:
            channel_aliases_used.add(f"{anode_name}->{resolved_anode}")
        if resolved_cathode != cathode_name:
            channel_aliases_used.add(f"{cathode_name}->{resolved_cathode}")

        montage_pairs.append(
            {
                "name": bipolar_name,
                "anode_name": resolved_anode,
                "cathode_name": resolved_cathode,
                "anode_index": channel_index[resolved_anode],
                "cathode_index": channel_index[resolved_cathode],
            }
        )

    return {
        "subject": Path(file_path).parent.name,
        "file_name": Path(file_path).name,
        "sfreq": float(raw.info["sfreq"]),
        "duration_seconds": float(raw.n_times / raw.info["sfreq"]),
        "first_samp": int(raw.first_samp),
        "last_samp": int(raw.last_samp),
        "total_channel_count": len(raw.ch_names),
        "eeg_channel_count": len(eeg_picks),
        "montage_pairs": tuple(montage_pairs),
        "plot_channel_names": tuple(pair["name"] for pair in montage_pairs),
        "source_channel_names": tuple(raw.ch_names[index] for index in eeg_picks),
        "channel_aliases_used": tuple(sorted(channel_aliases_used)),
        "missing_montage_pairs": tuple(missing_pairs),
        "highpass": raw.info["highpass"],
        "lowpass": raw.info["lowpass"],
    }


@lru_cache(maxsize=256)
def load_seizure_intervals(file_path: str) -> tuple[tuple[float, float], ...]:
    metadata = load_recording_metadata(file_path)
    seizure_file = Path(file_path).parent / f"{metadata['subject']}_sz_times.npy"

    if not seizure_file.exists() or seizure_file.name.startswith("._"):
        return ()

    seizure_array = np.asarray(np.load(seizure_file, allow_pickle=True), dtype=float)
    if seizure_array.size == 0:
        return ()

    seizure_array = seizure_array.reshape(-1, 2)
    intervals: list[tuple[float, float]] = []
    first_samp = metadata["first_samp"]
    last_samp = metadata["last_samp"]
    sfreq = metadata["sfreq"]

    for absolute_start, absolute_end in seizure_array:
        if absolute_end < first_samp or absolute_start > last_samp:
            continue

        clipped_start = max(float(absolute_start), float(first_samp))
        clipped_end = min(float(absolute_end), float(last_samp))
        start_seconds = (clipped_start - first_samp) / sfreq
        end_seconds = (clipped_end - first_samp) / sfreq

        if end_seconds >= start_seconds:
            intervals.append((float(start_seconds), float(end_seconds)))

    return tuple(intervals)


@lru_cache(maxsize=512)
def load_segment(
    file_path: str,
    start_seconds: float,
    window_seconds: int,
    notch_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    metadata = load_recording_metadata(file_path)
    montage_pairs = metadata["montage_pairs"]

    if not montage_pairs:
        return np.array([]), np.empty((0, 0))

    raw = mne.io.read_raw_fif(file_path, preload=False, verbose="ERROR")
    required_picks = tuple(
        sorted(
            {
                pair["anode_index"]
                for pair in montage_pairs
            }
            | {
                pair["cathode_index"]
                for pair in montage_pairs
            }
        )
    )

    sfreq = metadata["sfreq"]
    start_sample = max(0, int(start_seconds * sfreq))
    stop_sample = min(raw.n_times, start_sample + max(1, int(window_seconds * sfreq)))
    data, times = raw.get_data(
        picks=list(required_picks),
        start=start_sample,
        stop=stop_sample,
        return_times=True,
    )

    if data.size == 0:
        return times, data

    if notch_enabled and metadata["sfreq"] > (NOTCH_FREQUENCY_HZ * 2.0):
        data = mne.filter.notch_filter(
            data,
            Fs=metadata["sfreq"],
            freqs=[NOTCH_FREQUENCY_HZ],
            verbose="ERROR",
        )

    pick_to_position = {pick: index for index, pick in enumerate(required_picks)}
    bipolar_data = np.empty((len(montage_pairs), data.shape[1]), dtype=float)

    for index, pair in enumerate(montage_pairs):
        anode = data[pick_to_position[pair["anode_index"]]]
        cathode = data[pick_to_position[pair["cathode_index"]]]
        bipolar_data[index] = anode - cathode

    decimation = max(1, data.shape[1] // MAX_PLOT_POINTS)
    return times[::decimation], (bipolar_data[:, ::decimation] * 1e6)


def build_slider_marks(
    duration_seconds: float,
    seizure_intervals: tuple[tuple[float, float], ...],
) -> dict[float, dict[str, Any]]:
    marks: dict[float, dict[str, Any]] = {
        0.0: {
            "label": "0s",
            "style": {"color": "#5b766e"},
        },
        round(duration_seconds, 1): {
            "label": format_slider_seconds(duration_seconds),
            "style": {"color": "#5b766e"},
        },
    }

    for seizure_start, _ in seizure_intervals:
        mark_key = round(seizure_start, 1)
        marks[mark_key] = {
            "label": "|",
            "style": {
                "color": "#c62828",
                "fontSize": "20px",
                "fontWeight": "700",
                "lineHeight": "1",
            },
        }

    return marks


def build_summary(
    metadata: dict[str, Any],
    file_path: str,
    notch_enabled: bool,
    seizure_intervals: tuple[tuple[float, float], ...],
) -> html.Div:
    cards = [
        ("Subject", metadata["subject"]),
        ("File", metadata["file_name"]),
        ("Duration", format_duration(metadata["duration_seconds"])),
        ("Sampling", format_frequency(metadata["sfreq"])),
        ("Source EEG channels", str(metadata["eeg_channel_count"])),
        ("Montage channels", str(len(metadata["montage_pairs"]))),
        ("Seizures in file", str(len(seizure_intervals))),
        ("60 Hz notch", "On" if notch_enabled else "Off"),
        (
            "Filter band",
            f"{format_frequency(metadata['highpass'])} to {format_frequency(metadata['lowpass'])}",
        ),
    ]

    notes: list[html.Div] = []
    if metadata["eeg_channel_count"] == 0:
        notes.append(
            html.Div(
                "No channels were tagged as EEG in this file. Montage derivations are being built from matching channel names directly.",
                style={"color": "#7a3f18", "fontSize": "0.95rem", "marginTop": "12px"},
            )
        )

    if metadata["missing_montage_pairs"]:
        notes.append(
            html.Div(
                "Missing montage pairs: " + ", ".join(metadata["missing_montage_pairs"]),
                style={"color": "#7a3f18", "fontSize": "0.95rem", "marginTop": "12px"},
            )
        )

    if metadata["channel_aliases_used"]:
        notes.append(
            html.Div(
                "Channel aliases used: " + ", ".join(metadata["channel_aliases_used"]),
                style={"color": "#5b766e", "fontSize": "0.95rem", "marginTop": "12px"},
            )
        )

    if seizure_intervals:
        notes.append(
            html.Div(
                "Red seizure markers are shown on the preview slider and the EEG plot for this recording.",
                style={"color": "#5b766e", "fontSize": "0.95rem", "marginTop": "12px"},
            )
        )

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(label, style={"fontSize": "0.72rem", "color": "#5b766e"}),
                            html.Div(value, style={"fontSize": "0.92rem", "fontWeight": "600"}),
                        ],
                        style={
                            "backgroundColor": "#f4faf8",
                            "borderRadius": "12px",
                            "padding": "10px",
                            "minWidth": "120px",
                        },
                    )
                    for label, value in cards
                ],
                style={
                    "display": "grid",
                    "gap": "10px",
                    "gridTemplateColumns": "repeat(auto-fit, minmax(120px, 1fr))",
                },
            ),
            html.Div(
                [
                    html.Span("Path: ", style={"fontWeight": "600"}),
                    html.Code(file_path, style={"whiteSpace": "pre-wrap", "wordBreak": "break-word"}),
                ],
                style={"marginTop": "14px", "fontSize": "0.95rem", "color": "#45615a"},
            ),
            *notes,
        ]
    )


def build_figure(
    file_path: str | None,
    start_seconds: float,
    window_seconds: int,
    notch_enabled: bool,
) -> go.Figure:
    if not file_path:
        return empty_figure("Select a subject and .fif file to load EEG data.")

    try:
        metadata = load_recording_metadata(file_path)
        seizure_intervals = load_seizure_intervals(file_path)
        times, data_uv = load_segment(file_path, start_seconds, window_seconds, notch_enabled)
    except Exception as exc:
        return empty_figure(f"Could not load {Path(file_path).name}: {exc}")

    if data_uv.size == 0:
        if metadata["missing_montage_pairs"]:
            return empty_figure(
                f"{Path(file_path).name} is missing the channels needed for the neonatal bipolar montage."
            )
        return empty_figure(f"{Path(file_path).name} did not return any data for this preview window.")

    amplitude_reference = float(np.percentile(np.abs(data_uv), 95))
    spacing = max(50.0, amplitude_reference * 3.0)
    channel_names = metadata["plot_channel_names"]

    figure = go.Figure()
    tick_values: list[float] = []
    tick_text: list[str] = []

    for index, channel_name in enumerate(channel_names):
        offset = (len(channel_names) - index - 1) * spacing
        signal = data_uv[index]
        tick_values.append(offset)
        tick_text.append(channel_name)
        figure.add_trace(
            go.Scattergl(
                x=times,
                y=signal + offset,
                mode="lines",
                line={"width": 1.2, "color": "#0d6c63"},
                customdata=signal,
                hovertemplate=(
                    f"{channel_name}<br>"
                    "Time: %{x:.2f}s<br>"
                    "Amplitude: %{customdata:.1f} uV"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    figure.update_layout(
        template="plotly_white",
        height=max(520, 130 + (36 * len(channel_names))),
        margin={"l": 80, "r": 20, "t": 60, "b": 50},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f7fbfa",
        title=(
            f"{Path(file_path).name} | {window_seconds}s window "
            f"starting at {start_seconds:.1f}s | "
            f"60 Hz notch {'on' if notch_enabled else 'off'}"
        ),
        hovermode="x unified",
        uirevision=f"{file_path}:{int(notch_enabled)}",
    )

    visible_start = float(times[0])
    visible_end = float(times[-1])
    for seizure_start, seizure_end in seizure_intervals:
        if seizure_end < visible_start or seizure_start > visible_end:
            continue

        figure.add_vrect(
            x0=max(seizure_start, visible_start),
            x1=min(seizure_end, visible_end),
            fillcolor="#e53935",
            opacity=0.14,
            line_width=0,
            layer="below",
        )
        if visible_start <= seizure_start <= visible_end:
            figure.add_vline(
                x=seizure_start,
                line_color="#c62828",
                line_width=1.6,
                opacity=0.95,
            )

    figure.update_xaxes(
        title="Time (s)",
        gridcolor="#d6e4df",
        zeroline=False,
    )
    figure.update_yaxes(
        title="Channels",
        tickmode="array",
        tickvals=tick_values,
        ticktext=tick_text,
        gridcolor="#edf4f1",
        zeroline=False,
    )
    return figure


def serve_layout() -> html.Div:
    subject_map = scan_dataset()
    selected_subject, selected_file = first_selection(subject_map)
    selected_files = subject_map.get(selected_subject, ())

    return html.Div(
        [
            html.Div(
                [
                    html.H1(
                        "EEG FIF Browser",
                        style={"margin": 0, "fontSize": "1.7rem", "color": "#103b36"},
                    ),
                    html.P(
                        "Browse subjects, select a recording, and preview EEG traces from the chosen .fif file.",
                        style={"margin": "8px 0 0", "color": "#44635c", "fontSize": "0.96rem"},
                    ),
                    html.P(
                        [
                            html.Span("Data root: ", style={"fontWeight": "600"}),
                            html.Code(str(DATA_ROOT), style={"whiteSpace": "pre-wrap"}),
                        ],
                        style={"margin": "12px 0 0", "color": "#56716a"},
                    ),
                ],
                style={"marginBottom": "24px"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Subject", style={"fontWeight": "600", "display": "block"}),
                            dcc.Dropdown(
                                id="subject-dropdown",
                                options=[{"label": subject, "value": subject} for subject in subject_map],
                                value=selected_subject,
                                placeholder="Choose a subject directory",
                                clearable=False,
                                disabled=not subject_map,
                            ),
                        ],
                        style={"display": "grid", "gap": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("FIF file", style={"fontWeight": "600", "display": "block"}),
                            dcc.Dropdown(
                                id="file-dropdown",
                                options=file_options(selected_files),
                                value=selected_file,
                                placeholder="Choose a .fif file",
                                clearable=False,
                                disabled=not selected_files,
                            ),
                        ],
                        style={"display": "grid", "gap": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Preview window", style={"fontWeight": "600", "display": "block"}),
                            dcc.Dropdown(
                                id="window-dropdown",
                                options=[
                                    {"label": f"{seconds} seconds", "value": seconds}
                                    for seconds in WINDOW_OPTIONS
                                ],
                                value=10,
                                clearable=False,
                            ),
                        ],
                        style={"display": "grid", "gap": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Filters", style={"fontWeight": "600", "display": "block"}),
                            dcc.Checklist(
                                id="filter-checklist",
                                options=[
                                    {
                                        "label": f"Enable {int(NOTCH_FREQUENCY_HZ)} Hz notch filter",
                                        "value": "notch_60",
                                    }
                                ],
                                value=["notch_60"],
                                inputStyle={"marginRight": "8px"},
                                style={"color": "#234640", "paddingTop": "8px"},
                            ),
                        ],
                        style={"display": "grid", "gap": "8px"},
                    ),
                ],
                style={
                    **CARD_STYLE,
                    "display": "grid",
                    "gap": "16px",
                    "gridTemplateColumns": "repeat(auto-fit, minmax(240px, 1fr))",
                },
            ),
            html.Div(
                id="recording-summary",
                style={**CARD_STYLE, "marginTop": "20px", "padding": "14px"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                "Preview start (seconds)",
                                style={"fontWeight": "600", "color": "#234640"},
                            ),
                            html.Div(
                                id="preview-window-label",
                                style={"fontSize": "0.92rem", "color": "#58716b"},
                            ),
                        ]
                    ),
                    dcc.Slider(
                        id="start-slider",
                        min=0,
                        max=0,
                        marks={},
                        step=0.5,
                        value=0,
                        disabled=selected_file is None,
                        tooltip={"placement": "bottom", "always_visible": False},
                    ),
                ],
                style={**CARD_STYLE, "marginTop": "20px"},
            ),
            html.Div(
                dcc.Loading(
                    dcc.Graph(
                        id="eeg-graph",
                        figure=empty_figure("Select a subject and .fif file to load EEG data."),
                        config={"displaylogo": False},
                    ),
                    type="circle",
                ),
                style={**CARD_STYLE, "marginTop": "20px"},
            ),
        ],
        style={
            "maxWidth": "1400px",
            "margin": "0 auto",
            "padding": "28px",
            "fontFamily": "Helvetica, Arial, sans-serif",
            "background": "linear-gradient(180deg, #f1f7f5 0%, #f8fbfa 100%)",
            "minHeight": "100vh",
        },
    )


app = Dash(__name__)
app.title = "EEG Browser"
app.layout = serve_layout


@app.callback(
    Output("file-dropdown", "options"),
    Output("file-dropdown", "value"),
    Output("file-dropdown", "disabled"),
    Input("subject-dropdown", "value"),
)
def update_file_dropdown(subject: str | None) -> tuple[list[dict[str, str]], str | None, bool]:
    subject_map = scan_dataset()
    fif_files = subject_map.get(subject or "", ())

    if not fif_files:
        return [], None, True

    return file_options(fif_files), fif_files[0], False


@app.callback(
    Output("recording-summary", "children"),
    Output("start-slider", "max"),
    Output("start-slider", "value"),
    Output("start-slider", "marks"),
    Output("start-slider", "disabled"),
    Output("preview-window-label", "children"),
    Input("file-dropdown", "value"),
    Input("window-dropdown", "value"),
    Input("filter-checklist", "value"),
    State("start-slider", "value"),
)
def update_recording_context(
    file_path: str | None,
    window_seconds: int,
    filter_values: list[str] | None,
    current_start: float | None,
) -> tuple[html.Div, float, float, dict[float, dict[str, Any]], bool, str]:
    notch_enabled = bool(filter_values and "notch_60" in filter_values)

    if not file_path:
        return (
            html.Div(
                "The data root is empty or unavailable. Check the mount and select a subject once files are present.",
                style={"color": "#5f746f"},
            ),
            0,
            0,
            {},
            True,
            "No recording loaded.",
        )

    metadata = load_recording_metadata(file_path)
    seizure_intervals = load_seizure_intervals(file_path)
    max_start = metadata["duration_seconds"]
    clamped_start = min(current_start or 0.0, max_start)
    preview_end = min(metadata["duration_seconds"], clamped_start + float(window_seconds))
    label = (
        f"Showing {window_seconds}s from {clamped_start:.1f}s to {preview_end:.1f}s "
        f"of {format_duration(metadata['duration_seconds'])}."
    )

    return (
        build_summary(metadata, file_path, notch_enabled, seizure_intervals),
        max_start,
        clamped_start,
        build_slider_marks(metadata["duration_seconds"], seizure_intervals),
        False,
        label,
    )


@app.callback(
    Output("eeg-graph", "figure"),
    Input("file-dropdown", "value"),
    Input("start-slider", "value"),
    Input("window-dropdown", "value"),
    Input("filter-checklist", "value"),
)
def update_graph(
    file_path: str | None,
    start_seconds: float | None,
    window_seconds: int,
    filter_values: list[str] | None,
) -> go.Figure:
    notch_enabled = bool(filter_values and "notch_60" in filter_values)
    return build_figure(file_path, float(start_seconds or 0.0), int(window_seconds), notch_enabled)


def main() -> None:
    app.run(
        debug=False,
        host=os.environ.get("HEAL_DASH_HOST", "127.0.0.1"),
        port=int(os.environ.get("HEAL_DASH_PORT", "8050")),
    )


if __name__ == "__main__":
    main()
