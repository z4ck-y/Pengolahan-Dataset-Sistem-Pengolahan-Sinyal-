import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .. import data, ui
from ..config import DATASETS, PALETTE, STAGE_LABELS


def _scree(path):
    frame = data.csv(path)
    frame["cumulative"] = frame["ratio"].cumsum()
    figure = go.Figure()
    figure.add_bar(
        x=frame["PC"], y=frame["ratio"], name="Rasio varians",
        marker_color=PALETTE[0],
    )
    figure.add_scatter(
        x=frame["PC"], y=frame["cumulative"], mode="lines+markers",
        name="Kumulatif", yaxis="y2",
        line=dict(color=PALETTE[1], width=2),
    )
    figure.update_layout(
        height=370, yaxis_title="Rasio varians", xaxis_title="Komponen",
        yaxis=dict(tickformat=".0%"),
        yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.05]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.12, x=0),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return figure


def _loadings(path):
    frame = data.csv(path)
    pcs = [column for column in frame.columns if column.startswith("PC")]
    return frame, pcs


def render(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Analisis Komponen Utama (PCA)",
        "Skor, loadings, dan scree dari PCA tersimpan. Interpretasi bersifat eksploratif in-sample.",
        eyebrow="ANALITIK · PCA",
        badges=[f"{meta['package']} · {meta['name']}", "2D / 3D", "In-sample"],
    )
    stages = data.pca_stages(dataset)
    if not stages:
        ui.empty("PCA tidak tersedia", "Tidak ada folder PCA dengan scores.csv untuk dataset ini.")
        return

    folder = st.selectbox(
        "Pilih tahap PCA",
        stages,
        format_func=lambda path: STAGE_LABELS.get(path.name, path.name),
        key=f"pca_stage_{dataset}",
        help="Nama tahap mengikuti data yang menjadi input PCA.",
    )
    scores = data.csv(folder / "scores.csv")
    pcs = [column for column in scores.columns if column.startswith("PC")]
    columns = st.columns(4)
    columns[0].metric("Observasi", f"{len(scores):,}")
    columns[1].metric("Komponen", len(pcs))
    if "label" in scores.columns:
        columns[2].metric("Label unik", scores["label"].nunique())
    else:
        columns[2].metric("Label unik", "n/a")
    columns[3].metric("Tahap", STAGE_LABELS.get(folder.name, folder.name))

    color = "label" if "label" in scores.columns else None
    hover = ["record"] if "record" in scores.columns else None
    three = "PC3" in scores.columns

    variance_path = folder / "explained_variance.csv"
    ratio = {}
    if variance_path.is_file():
        variance_frame = data.csv(variance_path)
        if {"PC", "ratio"}.issubset(variance_frame.columns):
            ratio = dict(zip(variance_frame["PC"], variance_frame["ratio"]))

    ui.section("Skor PCA", "Warna mengikuti label tersimpan; hover menampilkan rekaman.")
    left, right, third = st.columns([1, 1, 1])
    with left:
        dimension = st.radio(
            "Dimensi", ["2D", "3D"] if three else ["2D"],
            horizontal=True, key=f"pca_dim_{dataset}",
        )
    with right:
        x_pc = st.selectbox("Sumbu X", pcs, key=f"pca_x_{dataset}")
    with third:
        y_pc = st.selectbox(
            "Sumbu Y", pcs, index=min(1, len(pcs) - 1), key=f"pca_y_{dataset}"
        )
    show_names = st.toggle(
        "Tampilkan nama rekaman", value=False, key=f"pca_names_{dataset}"
    )
    if dimension == "3D" and three:
        figure = px.scatter_3d(
            scores, x=x_pc, y=y_pc, z="PC3", color=color, hover_data=hover,
            title=f"PCA 3D · {STAGE_LABELS.get(folder.name, folder.name)}",
            color_discrete_sequence=PALETTE,
            opacity=.8,
        )
        figure.update_traces(marker=dict(size=3))
    else:
        figure = px.scatter(
            scores, x=x_pc, y=y_pc, color=color, hover_data=hover,
            title=f"PCA 2D · {STAGE_LABELS.get(folder.name, folder.name)}",
            color_discrete_sequence=PALETTE,
            opacity=.8,
            text="record" if show_names and "record" in scores.columns else None,
        )
        figure.update_traces(
            marker=dict(size=7, line=dict(width=.5, color="rgba(255,255,255,.6)")),
            textposition="top center",
        )
        if show_names and "record" in scores.columns:
            figure.update_traces(textfont=dict(size=8))
    figure.update_layout(
        height=560, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title=f"{x_pc} ({ratio.get(x_pc, 0):.1%})",
        yaxis_title=f"{y_pc} ({ratio.get(y_pc, 0):.1%})",
    )
    ui.plotly(figure)

    left, right = st.columns(2)
    with left:
        ui.section("Scree", "Batang rasio varians; garis adalah total kumulatif.")
        if variance_path.is_file():
            ui.plotly(_scree(variance_path))
            ui.dataframe(data.csv(variance_path), hide_index=True)
    with right:
        ui.section("Loadings", "20 fitur dengan kontribusi absolut terbesar.")
        loading_path = folder / "loadings.csv"
        if loading_path.is_file():
            loadings, pcs = _loadings(loading_path)
            if pcs:
                component = st.selectbox("Komponen", pcs, key=f"pca_pc_{dataset}")
                ordered = loadings.assign(abs_value=loadings[component].abs()).sort_values(
                    "abs_value", ascending=False
                ).drop(columns="abs_value").head(20)
                ui.dataframe(ordered, hide_index=True)
        else:
            st.info("File loadings tidak tersedia.")

    metrics = data.result("model_metrics.csv")
    if metrics is not None:
        rows = metrics.loc[
            (metrics["dataset"] == dataset) & metrics["silhouette"].notna()
            & (metrics["stage"].astype(str) == folder.name)
        ]
        if not rows.empty:
            ui.section("Silhouette deskriptif", "Nilai mendekati 1 menunjukkan pemisahan lebih baik.")
            display = rows[["stage", "model", "silhouette", "validation"]].copy()
            display["stage"] = display["stage"].map(
                lambda value: STAGE_LABELS.get(str(value), str(value))
            )
            display = display.rename(
                columns={"stage": "Tahap", "model": "Model", "validation": "Validasi"}
            )
            ui.dataframe(
                display,
                hide_index=True,
                column_config={
                    "silhouette": st.column_config.ProgressColumn(
                        "Silhouette", min_value=-1, max_value=1, format="%.3f"
                    )
                },
            )

    batch = folder / "batch_silhouette.csv"
    if batch.is_file():
        ui.section("Silhouette batch (calibration)", "Perbandingan batch untuk dataset calibration.")
        ui.dataframe(data.csv(batch), hide_index=True)

    ui.note(
        "PCA tidak memasukkan data uji baru dan tidak membuktikan kemampuan prediksi. "
        "Warna label berasal dari label tersimpan pada hasil pengolahan."
    )
