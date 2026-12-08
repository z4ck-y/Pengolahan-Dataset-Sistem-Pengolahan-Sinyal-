import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .. import data, ui
from ..config import DATASETS, PALETTE, STAGE_LABELS


def _load(dataset, stage, key):
    options = data.records(dataset, stage)
    record = ui.record_select(
        options, key, dataset=dataset,
        label=f"Pilih rekaman · {STAGE_LABELS.get(stage, stage)}",
    )
    if record is None:
        return None
    status, row, path = data.stage_status(dataset, record, stage)
    if status != "available":
        ui.status_message(status)
        if row is not None:
            st.caption(f"Metode: {row.get('method', '')}")
        return None
    arrays = data.npz(path)
    return record, row, path, arrays


def _mask_counts(mask, labels):
    counts = np.asarray(mask).sum(axis=0)
    return pd.DataFrame({"channel": labels, "flagged": counts})


def render_cleaning(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Pembersihan Sinyal",
        "Perbandingan sinyal cleaned dengan penanda invalid, sentinel, dan kandidat spike yang tersimpan.",
        eyebrow="PIPELINE · CLEANING",
        badges=[f"{meta['package']} · {meta['name']}", "Output tersimpan", "Penanda audit"],
    )
    loaded = _load(dataset, "cleaned", f"cleaning_{dataset}")
    if loaded is None:
        return
    record, row, path, arrays = loaded
    values = data.matrix(arrays, "x")
    labels = data.labels_for(arrays, values.shape[1])
    axis = data.axis_for(arrays, len(values))
    unit = row.get("axis_unit") or "indeks"

    invalid = arrays.get("invalid_mask")
    spikes = arrays.get("spike_candidate")
    low = arrays.get("low_value_candidate")
    columns = st.columns(5)
    columns[0].metric("Sampel", f"{len(values):,}")
    columns[1].metric("Kanal", values.shape[1])
    columns[2].metric("Nilai dimask", f"{int(np.asarray(invalid).sum()) if invalid is not None else 0:,}")
    columns[3].metric("Kandidat spike", f"{int(np.asarray(spikes).sum()) if spikes is not None else 0:,}")
    columns[4].metric("Nilai non-finite", f"{int((~np.isfinite(values)).sum()):,}")

    ui.section("Sinyal cleaned", record)
    chosen = ui.channel_select(labels, f"cleaning_{dataset}", maximum=6)
    points = st.select_slider(
        "Resolusi tampilan",
        options=[800, 1600, 2400, 4800, 8000],
        value=2400,
        key=f"cleaning_points_{dataset}_{record}",
        help="Semakin tinggi, semakin detail; zoom tetap aktif di grafik.",
    )
    if chosen:
        figure, step = ui.line_figure(
            axis, values, labels, chosen,
            f"Cleaned - {record}", f"Sumbu ({unit})", "Nilai cleaned",
            max_points=points,
        )
        ui.plotly(figure)
        st.caption(f"Visualisasi setiap {step} sampel. Posisi NaN adalah sampel yang dimask.")

    left, right = st.columns(2)
    with left:
        ui.section("Sampel bertanda")
        if invalid is not None:
            ui.dataframe(_mask_counts(invalid, labels).rename(columns={"flagged": "invalid_mask"}), hide_index=True)
        if spikes is not None:
            ui.dataframe(_mask_counts(spikes, labels).rename(columns={"flagged": "spike_candidate"}), hide_index=True)
        if low is not None and np.asarray(low).any():
            st.caption("Kandidat nilai rendah (<= -1000) tersedia pada dataset calibration.")
    with right:
        ui.section("Audit rekaman ini")
        audit = data.report("quality_audit")
        if audit is not None:
            rows = audit.loc[(audit["dataset"] == dataset) & (audit["record"].astype(str) == record)]
            if not rows.empty:
                record_row = rows.iloc[0].to_frame("value")
                record_row.index.name = "field"
                ui.dataframe(record_row.reset_index().astype(str), hide_index=True)
            else:
                st.info("Baris audit tidak ditemukan.")
        st.caption(row.get("method", ""))
        st.caption(f"File: {path.relative_to(data.ROOT)}")

    with st.expander("Daftar array NPZ"):
        ui.dataframe(ui.array_table(arrays), hide_index=True)


def render_preprocessing(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Praproses Sinyal",
        "Tampilan anchor, z-score, dan respons relatif yang tersimpan. Semua bersifat eksploratif.",
        eyebrow="PIPELINE · PREPROCESSING",
        badges=[f"{meta['package']} · {meta['name']}", "Anchor median", "Eksploratif"],
    )
    loaded = _load(dataset, "preprocessed", f"preprocessing_{dataset}")
    if loaded is None:
        return
    record, row, path, arrays = loaded
    labels = data.labels_for(arrays, data.matrix(arrays, "x").shape[1])
    axis = data.axis_for(arrays, len(arrays["x"]))
    unit = row.get("axis_unit") or "indeks"

    ui.section("Variabel ditampilkan", record)
    variable = st.selectbox(
        "Variabel",
        ["x", "zscore", "relative"],
        format_func=lambda value: {
            "x": "x · anchor subtraction / level asli",
            "zscore": "z-score per kanal",
            "relative": "Respons relatif terhadap anchor",
        }[value],
        key=f"preprocessing_variable_{dataset}",
    )
    values = data.matrix(arrays, variable)
    chosen = ui.channel_select(labels, f"preprocessing_{dataset}", maximum=6)
    points = st.select_slider(
        "Resolusi tampilan",
        options=[800, 1600, 2400, 4800, 8000],
        value=2400,
        key=f"preprocessing_points_{dataset}_{record}",
    )
    if chosen:
        figure, step = ui.line_figure(
            axis, values, labels, chosen,
            f"{variable} - {record}", f"Sumbu ({unit})", variable,
            max_points=points,
        )
        ui.plotly(figure)
        st.caption(f"Visualisasi setiap {step} sampel.")

    anchor = np.asarray(arrays.get("anchor", []))
    if anchor.ndim == 1 and len(anchor) == len(labels):
        ui.section("Anchor per kanal", "Anchor bukan baseline udara bersih terverifikasi.")
        figure = px.bar(
            pd.DataFrame({"channel": labels, "anchor": anchor}),
            x="channel", y="anchor", title="Anchor median awal",
        )
        figure.update_traces(marker_color=PALETTE[1])
        figure.update_layout(
            height=380, xaxis_title="Kanal", yaxis_title="Nilai anchor",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=50, b=20),
        )
        ui.plotly(figure)

    parameters = data.parse_params(row)
    ui.note(
        f"{row.get('method', '')} Parameter: {json.dumps(parameters, ensure_ascii=False)}. "
        "Anchor bukan baseline udara bersih terverifikasi."
    )
    with st.expander("Daftar array NPZ"):
        ui.dataframe(ui.array_table(arrays), hide_index=True)
    st.caption(f"File: {path.relative_to(data.ROOT)}")


def _response_figure(arrays, kind):
    if kind == "magnitude":
        fir = np.abs(np.asarray(arrays["fir_magnitude"], dtype=float))
        iir = np.abs(np.asarray(arrays["iir_magnitude"], dtype=float))
        fir_values, iir_values, title, y_title = 20 * np.log10(np.maximum(fir, 1e-12)), 20 * np.log10(np.maximum(iir, 1e-12)), "Magnitudo respons (dB)", "dB"
    elif kind == "phase":
        fir_values = np.asarray(arrays["fir_phase"], dtype=float)
        iir_values = np.asarray(arrays["iir_phase"], dtype=float)
        title, y_title = "Fase respons", "radian"
    else:
        fir_values = np.asarray(arrays["fir_group_delay"], dtype=float)
        iir_values = np.asarray(arrays["iir_group_delay"], dtype=float)
        title, y_title = "Group delay", "sampel"
    fir_x = np.asarray(arrays["response_frequency"], dtype=float)
    iir_x = np.asarray(arrays["response_frequency"], dtype=float)
    figure = go.Figure()
    figure.add_trace(go.Scattergl(
        x=fir_x, y=fir_values, mode="lines", name="FIR",
        line=dict(color=PALETTE[0], width=2),
    ))
    figure.add_trace(go.Scattergl(
        x=iir_x, y=iir_values, mode="lines", name="IIR Butterworth",
        line=dict(color=PALETTE[3], width=2),
    ))
    figure.update_layout(
        title=title, xaxis_title="Frekuensi ternormalisasi (cycles/sample)",
        yaxis_title=y_title, height=420, margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=0),
    )
    return figure


def render_filtering(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Penyaringan Sinyal",
        "Perbandingan filter primer/alternatif, respons FIR/IIR, dan mode kausal vs zero-phase.",
        eyebrow="PIPELINE · FILTERING",
        badges=[f"{meta['package']} · {meta['name']}", "FIR / IIR", "Kausal vs zero-phase"],
    )
    options = data.records(dataset, "filtered")
    if not options:
        ui.status_message("not_applicable")
        frame = data.dataset_frame(dataset)
        rows = frame.loc[frame["stage"] == "filtered"]
        if not rows.empty:
            st.caption(f"Alasan manifest: {rows.iloc[0].get('method', '')} - {rows.iloc[0].get('parameters', '')}")
        st.caption(DATASETS[dataset]["axis_note"])
        return

    record = ui.record_select(options, "filtering", dataset=dataset, label="Pilih rekaman · Filtered")
    if record is None:
        return
    status, row, path = data.stage_status(dataset, record, "filtered")
    if status != "available":
        ui.status_message(status)
        return
    arrays = data.npz(path)
    primary = data.matrix(arrays, "x")
    alternative = data.matrix(arrays, "alternative")
    labels = data.channel_names(dataset, record, primary.shape[1])
    axis = data.axis_for(arrays, len(primary))
    unit = row.get("axis_unit") or "indeks"
    parameters = data.parse_params(row)
    valid = arrays.get("valid_channel")

    columns = st.columns(4)
    columns[0].metric("Sampel", f"{len(primary):,}")
    columns[1].metric("Kanal valid untuk filter", f"{int(np.asarray(valid).sum()) if valid is not None else primary.shape[1]}")
    columns[2].metric("Filter primer", str(parameters.get("primary", "n/a")))
    columns[3].metric("Window M", str(parameters.get("M", "n/a")))

    ui.section("Perbandingan sinyal", record)
    chosen = ui.channel_select(labels, f"filtering_{dataset}", maximum=3)
    mode = st.radio(
        "Tampilan",
        ["Primer + alternatif", "Primer saja", "Alternatif saja"],
        horizontal=True,
        key=f"filtering_mode_{dataset}_{record}",
    )
    points = st.select_slider(
        "Resolusi tampilan",
        options=[800, 1600, 2400, 4800, 8000],
        value=2400,
        key=f"filtering_points_{dataset}_{record}",
    )
    if chosen:
        traces = []
        for position, label in enumerate(chosen[:3]):
            index = labels.index(label)
            color = PALETTE[position % len(PALETTE)]
            if mode in ("Primer + alternatif", "Primer saja"):
                traces.append({
                    "values": primary, "index": index,
                    "name": f"{label} · primer", "color": color,
                })
            if mode in ("Primer + alternatif", "Alternatif saja"):
                traces.append({
                    "values": alternative, "index": index,
                    "name": f"{label} · alternatif", "dash": "dot", "color": color,
                })
        figure, step = ui.traces_figure(
            axis, traces, f"Filter primer vs alternatif - {record}",
            f"Sumbu ({unit})", "Nilai sinyal", max_points=points,
        )
        ui.plotly(figure)
        st.caption(f"Visualisasi setiap {step} sampel.")

    comparison = data.report("filter_comparison")
    if comparison is not None:
        row_compare = comparison.loc[
            (comparison["dataset"] == dataset) & (comparison["record"].astype(str) == record)
        ]
        if not row_compare.empty:
            ui.section("Perbandingan filter tersimpan", "RMSE dihitung terhadap cleaned, bukan sinyal benar.")
            compare_row = row_compare.iloc[0].to_frame("value")
            compare_row.index.name = "field"
            ui.dataframe(compare_row.reset_index().astype(str), hide_index=True)
            st.caption("RMSE adalah selisih terhadap cleaned, bukan error terhadap sinyal benar.")

    causal = arrays.get("iir_causal")
    zero = arrays.get("iir_zero_phase")
    if causal is not None and zero is not None and valid is not None:
        valid_labels = [label for label, flag in zip(labels, valid) if bool(flag)]
        if valid_labels:
            ui.section("Kausal vs zero-phase", "Pilih kanal untuk melihat perbedaan fase dan delay.")
            channel = st.selectbox(
                "Kanal",
                valid_labels,
                key=f"filter_phase_channel_{dataset}_{record}",
            )
            index = valid_labels.index(channel)
            figure = go.Figure()
            figure.add_trace(go.Scattergl(
                x=axis, y=np.asarray(causal)[:, index], mode="lines",
                name="IIR kausal", line=dict(color=PALETTE[0], width=2),
            ))
            figure.add_trace(go.Scattergl(
                x=axis, y=np.asarray(zero)[:, index], mode="lines",
                name="IIR zero-phase", line=dict(color=PALETTE[1], width=2, dash="dot"),
            ))
            figure.update_layout(
                title=f"Kausal vs zero-phase - {channel}", xaxis_title=f"Sumbu ({unit})",
                yaxis_title="Nilai sinyal", height=420, margin=dict(l=20, r=20, t=55, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=1.08, x=0),
            )
            ui.plotly(figure)

    ui.section("Respons filter", "Magnitudo, fase, dan group delay dari hasil tersimpan.")
    response_options = {
        "Magnitudo (dB)": "magnitude",
        "Fase (radian)": "phase",
        "Group delay (sampel)": "group delay",
    }
    response = st.radio(
        "Jenis respons",
        list(response_options),
        horizontal=True,
        key=f"filter_response_kind_{dataset}",
    )
    ui.plotly(_response_figure(arrays, response_options[response]))

    ui.note(
        "Filter offline simetris dapat melihat sampel setelah titik waktu; bukan penilaian deteksi realtime. "
        "Parameter cutoff adalah kandidat pedagogis, bukan hasil optimasi."
    )
    with st.expander("Daftar array NPZ"):
        ui.dataframe(ui.array_table(arrays), hide_index=True)
    st.caption(f"File: {path.relative_to(data.ROOT)}")
