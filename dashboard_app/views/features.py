import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from .. import data, ui
from ..config import DATASETS, PALETTE, feature_label


def render(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Ekstraksi Fitur",
        "Matriks fitur tersimpan per tahap. Tabel dan statistik bersifat deskriptif.",
        eyebrow="ANALITIK · FITUR",
        badges=[f"{meta['package']} · {meta['name']}", "Matriks tersimpan", "Deskriptif"],
    )
    files = data.feature_files(dataset)
    if not files:
        ui.empty("Fitur tidak tersedia", "Folder data/features untuk dataset ini kosong.")
        return

    path = st.selectbox(
        "Pilih matriks fitur",
        files,
        format_func=lambda item: feature_label(item.stem),
        key=f"feature_file_{dataset}",
        help="Urutan mengikuti tahap pipeline: raw, cleaned, filtered, lalu varian khusus dataset.",
    )
    frame = data.csv(path)
    columns = st.columns(4)
    columns[0].metric("Observasi", f"{len(frame):,}")
    columns[1].metric("Kolom", f"{len(frame.columns):,}")
    columns[2].metric("Kolom numerik", f"{len(frame.select_dtypes(include='number').columns):,}")
    columns[3].metric("Sel hilang", f"{int(frame.isna().sum().sum()):,}")
    st.caption(f"File: {path.relative_to(data.ROOT)}")

    stem = path.stem
    if dataset == "calibration" and stem == "filtered":
        st.warning(
            "Matriks fitur filtered memiliki 419 baris, tetapi NPZ filtered hanya tersedia untuk 118 rekaman. "
            "Rekaman lain memakai cleaned tanpa filter."
        )
    if dataset == "fruit" and stem.startswith("fused_filtered"):
        st.warning("Fruit tidak difilter; matriks fused_filtered identik dengan fused_cleaned/raw.")
    ui.note(DATASETS[dataset]["caveat"])

    ui.section("Tabel fitur", "100 baris pertama ditampilkan; unduhan berisi seluruh file.")
    ui.dataframe(frame.head(100))
    ui.download_button(path, "Unduh tabel fitur (CSV)", path.name)

    numeric_all = frame.select_dtypes(include="number").columns.tolist()
    numeric = [
        column for column in numeric_all
        if str(column).lower() not in {"label", "target", "group"}
    ] or numeric_all
    if numeric:
        ui.section("Distribusi fitur", "Pilih fitur, atur skala, lalu hover/zoom pada grafik.")
        left, right = st.columns([2, 1])
        with left:
            feature = st.selectbox("Pilih fitur", numeric, key=f"feature_hist_{dataset}_{stem}")
        with right:
            log_y = st.toggle("Skala Y logaritmik", value=False, key=f"feature_log_{dataset}_{stem}")
        series = frame[feature].replace([np.inf, -np.inf], np.nan).dropna()
        stats = st.columns(4)
        stats[0].metric("Minimum", f"{series.min():.4g}" if len(series) else "n/a")
        stats[1].metric("Median", f"{series.median():.4g}" if len(series) else "n/a")
        stats[2].metric("Maksimum", f"{series.max():.4g}" if len(series) else "n/a")
        stats[3].metric("Standar deviasi", f"{series.std():.4g}" if len(series) else "n/a")
        figure = px.histogram(
            frame, x=feature, nbins=40, title=f"Distribusi {feature}",
            color_discrete_sequence=[PALETTE[0]],
        )
        figure.update_layout(
            height=400, margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            bargap=.03,
        )
        if log_y:
            figure.update_yaxes(type="log")
        ui.plotly(figure)

        if "label" in frame.columns and frame["label"].nunique() > 1:
            ui.section("Perbandingan per label", "Filter kelas dan tampilkan outlier bila diperlukan.")
            all_labels = frame["label"].astype(str)
            ranked = all_labels.value_counts().index.tolist()
            left, right = st.columns([2, 1])
            with left:
                selected_labels = st.multiselect(
                    "Kelas ditampilkan",
                    ranked,
                    default=ranked[:min(8, len(ranked))],
                    key=f"feature_labels_{dataset}_{stem}",
                )
            with right:
                show_outliers = st.toggle(
                    "Tampilkan outlier", value=True,
                    key=f"feature_outliers_{dataset}_{stem}",
                )
            if not selected_labels:
                st.info("Pilih minimal satu kelas.")
            else:
                subset = frame.loc[all_labels.isin(selected_labels)].copy()
                subset["label"] = subset["label"].astype(str)
                figure = px.box(
                    subset, x="label", y=feature, color="label",
                    title=f"{feature} per label",
                    color_discrete_sequence=PALETTE,
                    points="outliers" if show_outliers else False,
                )
                figure.update_layout(
                    height=430, showlegend=False, xaxis_title="Label",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                ui.plotly(figure)

        ui.section("Korelasi fitur", "Pilih maksimal 30 kolom numerik.")
        default = numeric[:min(12, len(numeric))]
        chosen = st.multiselect(
            "Kolom korelasi", numeric, default=default,
            max_selections=30, key=f"feature_corr_{dataset}_{stem}",
        )
        if len(chosen) >= 2:
            correlation = frame[chosen].replace([np.inf, -np.inf], np.nan).corr()
            figure = px.imshow(
                correlation, aspect="auto", color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, title="Korelasi Pearson",
            )
            figure.update_layout(height=520)
            ui.plotly(figure)

    with st.expander("Tipe data dan nilai hilang"):
        overview = pd.DataFrame({
            "column": frame.columns,
            "dtype": [str(dtype) for dtype in frame.dtypes],
            "missing": frame.isna().sum().to_numpy(),
        })
        ui.dataframe(overview, hide_index=True)
