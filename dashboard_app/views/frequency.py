import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.signal import find_peaks

from .. import data, ui
from ..config import DATASETS, PALETTE

_VALUE_LABELS = {
    "power": "Power",
    "welch_psd": "PSD",
    "periodogram": "Periodogram",
}


def _slug(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "spektrum"


def _top_peaks(x, values, count):
    x = np.asarray(x, dtype=float)
    y = np.asarray(values, dtype=float)
    if not np.isfinite(y).any():
        return []
    work = np.where(np.isfinite(y), y, -np.inf)
    indices, _ = find_peaks(work)
    if indices.size == 0:
        indices = np.asarray([int(np.argmax(work))])
    ranked = indices[np.argsort(work[indices])[::-1][:count]]
    return [
        (int(index), float(x[index]), float(work[index]))
        for index in ranked
    ]


def _peak_frame(x, series, unit, count):
    rows = []
    for label, values in series.items():
        for rank, (_, frequency, value) in enumerate(_top_peaks(x, values, count), start=1):
            rows.append({
                "Sumber": label,
                "Peringkat": rank,
                f"Frekuensi ({unit})": frequency,
                "Nilai": value,
            })
    return pd.DataFrame(rows)


def _series_png(x, series, unit, value_label, title, log_scale):
    figure = Figure(figsize=(9, 4.4), dpi=150)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    for position, (label, values) in enumerate(series.items()):
        axis.plot(
            x, values, label=label, linewidth=1.6,
            color=PALETTE[position % len(PALETTE)],
        )
    if log_scale:
        axis.set_yscale("log")
    axis.set_xlabel(f"Frekuensi ({unit})")
    axis.set_ylabel(value_label)
    axis.set_title(title)
    axis.grid(True, alpha=.25)
    if len(series) > 1:
        axis.legend(loc="upper right", fontsize=8, frameon=False)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def _stft_png(time, frequency, magnitude, unit):
    figure = Figure(figsize=(9, 4.8), dpi=150)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    mesh = axis.pcolormesh(
        time, frequency, magnitude, shading="auto", cmap="turbo",
    )
    figure.colorbar(mesh, ax=axis, label="Magnitudo")
    axis.set_xlabel("Posisi window")
    axis.set_ylabel(f"Frekuensi ({unit})")
    axis.set_title("STFT kanal valid pertama")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def _exports(result, stem):
    ui.section(
        "Ekspor dan puncak frekuensi",
        "CSV dan PNG mengikuti kanal, skala, serta metode yang sedang ditampilkan.",
    )
    left, right = st.columns(2)
    with left:
        st.download_button(
            "Unduh spektrum (CSV)",
            result["csv"].to_csv(index=False).encode("utf-8"),
            file_name=f"{stem}_spektrum.csv",
            mime="text/csv",
            key=f"frequency_csv_{stem}",
        )
    with right:
        st.download_button(
            "Unduh spektrum (PNG)",
            result["png"],
            file_name=f"{stem}_spektrum.png",
            mime="image/png",
            key=f"frequency_png_{stem}",
        )

    peaks = result["peaks"]
    st.caption("Puncak dihitung sebagai maksimum lokal pada data tersimpan; titik ujung sumbu tidak dihitung.")
    if peaks.empty:
        st.info("Tidak ada puncak lokal yang dapat ditampilkan.")
    else:
        ui.dataframe(peaks, hide_index=True)
        ui.download_frame(
            peaks,
            "Unduh tabel puncak (CSV)",
            f"{stem}_puncak.csv",
            key=f"frequency_peaks_{stem}",
        )


def _spectrum(arrays, x_key, y_key, unit, labels, scope, peak_count, title):
    x = np.asarray(arrays[x_key], dtype=float)
    y = np.asarray(arrays[y_key])
    if y.ndim == 1:
        y = y[:, None]
    chosen = st.multiselect(
        "Kanal spektrum",
        labels,
        default=labels[:min(3, len(labels))],
        max_selections=6,
        key=f"frequency_channels_{scope}",
        help="Pilih maksimal enam kanal agar spektrum tetap mudah dibaca.",
    )
    if not chosen:
        st.info("Pilih minimal satu kanal.")
        return None
    left, right = st.columns(2)
    with left:
        log_scale = st.checkbox("Skala logaritmik", value=False, key=f"frequency_log_{scope}")
    with right:
        show_peaks = st.checkbox("Tandai puncak", value=False, key=f"frequency_peaks_{scope}")

    series = {}
    peaks_by_label = {}
    for label in chosen:
        index = labels.index(label)
        values = y[:, index]
        series[label] = values
        peaks_by_label[label] = _top_peaks(x, values, peak_count)

    figure = go.Figure()
    for position, (label, values) in enumerate(series.items()):
        color = PALETTE[position % len(PALETTE)]
        figure.add_trace(go.Scattergl(
            x=x, y=values, mode="lines", name=label,
            line=dict(color=color, width=2),
        ))
        peaks = peaks_by_label[label]
        if show_peaks and peaks:
            figure.add_trace(go.Scatter(
                x=[item[1] for item in peaks],
                y=[item[2] for item in peaks],
                mode="markers",
                marker=dict(color=color, size=8, line=dict(color="#ffffff", width=1)),
                name=f"Puncak {label}", showlegend=False,
                hovertemplate=f"{label}<br>f=%{{x:.4g}}<br>nilai=%{{y:.4g}}<extra></extra>",
            ))
    figure.update_layout(
        xaxis_title=f"Frekuensi ({unit})", yaxis_title=y_key,
        height=460, hovermode="x unified", margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=0),
    )
    if log_scale:
        figure.update_yaxes(type="log")
    ui.plotly(figure)

    csv = pd.DataFrame({f"Frekuensi ({unit})": x})
    for label, values in series.items():
        csv[label] = values
    return {
        "csv": csv,
        "png": _series_png(x, series, unit, _VALUE_LABELS.get(y_key, y_key), title, log_scale),
        "peaks": _peak_frame(x, series, unit, peak_count),
    }


def _window_spectrum(arrays, unit, labels, scope, peak_count):
    channel = st.selectbox("Kanal", labels, key=f"frequency_window_channel_{scope}")
    index = labels.index(channel)
    x = np.asarray(arrays["frequency"], dtype=float)
    series = {}
    for name in ("boxcar", "hann", "hamming", "blackman"):
        key = f"{name}_amplitude"
        if key not in arrays:
            continue
        values = np.asarray(arrays[key])
        if values.ndim == 1:
            values = values[:, None]
        series[name] = values[:, index]
    if not series:
        st.info("Amplitudo jendela tidak tersedia pada rekaman ini.")
        return None

    figure = go.Figure()
    for position, (name, values) in enumerate(series.items()):
        figure.add_trace(go.Scattergl(
            x=x, y=values, mode="lines", name=name,
            line=dict(color=PALETTE[position % len(PALETTE)], width=2),
        ))
    figure.update_layout(
        title=f"Amplitudo dengan koreksi coherent gain - {channel}",
        xaxis_title=f"Frekuensi ({unit})", yaxis_title="Amplitudo",
        height=460, hovermode="x unified", margin=dict(l=20, r=20, t=55, b=20),
    )
    ui.plotly(figure)

    csv = pd.DataFrame({f"Frekuensi ({unit})": x})
    for name, values in series.items():
        csv[name] = values
    return {
        "csv": csv,
        "png": _series_png(x, series, unit, "Amplitudo", f"Jendela · {channel}", False),
        "peaks": _peak_frame(x, series, unit, peak_count),
    }


def _stft_spectrum(arrays, unit, peak_count):
    time = arrays.get("stft_time")
    frequency = arrays.get("stft_frequency")
    magnitude = arrays.get("stft_magnitude")
    if time is None or frequency is None or magnitude is None:
        st.info("STFT tidak tersedia pada rekaman ini.")
        return None
    time = np.asarray(time, dtype=float)
    frequency = np.asarray(frequency, dtype=float)
    magnitude = np.asarray(magnitude, dtype=float)
    figure = go.Figure(go.Heatmap(
        x=time, y=frequency, z=magnitude, colorscale="Turbo",
        colorbar=dict(title="Magnitudo"),
        hovertemplate="window=%{x}<br>frekuensi=%{y:.4g}<br>magnitudo=%{z:.4g}<extra></extra>",
    ))
    figure.update_layout(
        title="STFT kanal valid pertama", xaxis_title="Posisi window",
        yaxis_title=f"Frekuensi ({unit})", height=480,
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    ui.plotly(figure)

    csv = pd.DataFrame({
        "Waktu": np.repeat(time, len(frequency)),
        f"Frekuensi ({unit})": np.tile(frequency, len(time)),
        "Magnitudo": magnitude.T.ravel(),
    })
    mean_magnitude = np.nanmean(magnitude, axis=1)
    return {
        "csv": csv,
        "png": _stft_png(time, frequency, magnitude, unit),
        "peaks": _peak_frame(
            frequency, {"Rata-rata STFT": mean_magnitude}, unit, peak_count,
        ),
    }


def render(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Analisis Frekuensi",
        "FFT, jendela, Welch, periodogram, dan STFT dari hasil tersimpan. Satuan tidak diasumsikan Hz.",
        eyebrow="PIPELINE · FREKUENSI",
        badges=[f"{meta['package']} · {meta['name']}", "FFT / Welch / STFT", "Satuan dari metadata"],
    )
    options = data.records(dataset, "frequency")
    if not options:
        ui.status_message("not_applicable")
        frame = data.dataset_frame(dataset)
        rows = frame.loc[frame["stage"] == "frequency"]
        if not rows.empty:
            st.caption(f"Alasan manifest: {rows.iloc[0].get('method', '')} - {rows.iloc[0].get('parameters', '')}")
        st.caption(DATASETS[dataset]["axis_note"])
        return

    record = ui.record_select(
        options, f"frequency_{dataset}", dataset=dataset,
        label="Pilih rekaman · Frekuensi",
    )
    if record is None:
        return
    status, row, path = data.stage_status(dataset, record, "frequency")
    if status != "available":
        ui.status_message(status)
        return
    arrays = data.npz(path)
    parameters = data.parse_params(row)
    unit = parameters.get("frequency_unit") or f"cycles/{row.get('axis_unit', 'index')}"
    power = np.asarray(arrays.get("power"))
    width = power.shape[1] if power.ndim == 2 else 1
    labels = data.channel_names(dataset, record, width)
    valid = arrays.get("valid_channel")

    columns = st.columns(4)
    columns[0].metric("Titik frekuensi", f"{len(arrays['frequency']):,}")
    columns[1].metric("Kanal", width)
    columns[2].metric("Kanal valid", f"{int(np.asarray(valid).sum()) if valid is not None else width}")
    columns[3].metric("Resolusi", f"{parameters.get('resolution', 'n/a')}")

    ui.section("Metode spektrum", f"Satuan frekuensi: {unit}")
    method = st.radio(
        "Pilih metode",
        ["FFT (power)", "Jendela (amplitudo)", "Welch PSD", "Periodogram", "STFT"],
        horizontal=True,
        key=f"frequency_method_{dataset}",
    )
    peak_count = st.slider(
        "Jumlah puncak per sumber",
        min_value=1,
        max_value=10,
        value=5,
        key=f"frequency_peak_count_{dataset}",
        help="Dipakai untuk penanda pada grafik dan tabel puncak frekuensi.",
    )

    scope = f"{dataset}_{record}"
    stem = f"{_slug(dataset)}_{_slug(record)}"
    result = None
    if method == "FFT (power)":
        result = _spectrum(
            arrays, "frequency", "power", unit, labels, scope, peak_count,
            f"FFT · {record}",
        )
        stem = f"{stem}_fft"
    elif method == "Welch PSD":
        result = _spectrum(
            arrays, "welch_frequency", "welch_psd", unit, labels, scope, peak_count,
            f"Welch PSD · {record}",
        )
        stem = f"{stem}_welch"
    elif method == "Periodogram":
        result = _spectrum(
            arrays, "periodogram_frequency", "periodogram", unit, labels, scope, peak_count,
            f"Periodogram · {record}",
        )
        stem = f"{stem}_periodogram"
    elif method == "Jendela (amplitudo)":
        result = _window_spectrum(arrays, unit, labels, scope, peak_count)
        stem = f"{stem}_jendela"
    else:
        result = _stft_spectrum(arrays, unit, peak_count)
        stem = f"{stem}_stft"

    if result is not None:
        _exports(result, stem)

    parseval = parameters.get("parseval_absolute_error")
    if parseval is not None:
        st.caption(f"Galat absolut Parseval tersimpan: {parseval}")
    ui.note(
        "Sumbu frekuensi mengikuti metadata tersimpan. Jangan menyebut Hz bila periode sampling "
        "fisik belum terverifikasi. Fruit tidak memiliki FFT temporal langsung."
    )
    with st.expander("Daftar array NPZ"):
        ui.dataframe(ui.array_table(arrays), hide_index=True)
    st.caption(f"File: {path.relative_to(data.ROOT)}")
