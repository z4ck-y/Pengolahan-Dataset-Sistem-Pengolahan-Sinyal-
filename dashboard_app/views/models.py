import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .. import data, ui
from ..config import (
    DATASETS, MODEL_LABELS, PALETTE, STAGE_LABELS,
    experiment_label, target_label,
)


def _confusion(folder):
    path = folder / "confusion.csv"
    if not path.is_file():
        return
    frame = data.csv(path)
    row_labels = frame.iloc[:, 0].astype(str).tolist()
    column_labels = [str(column) for column in frame.columns[1:]]
    values = frame.iloc[:, 1:].to_numpy(float)
    figure = go.Figure(go.Heatmap(
        z=values, x=column_labels, y=row_labels, colorscale="Blues",
        text=values.astype(int), texttemplate="%{text}", textfont=dict(size=9),
        colorbar=dict(title="Jumlah"),
    ))
    figure.update_layout(
        title="Confusion matrix", xaxis_title="Prediksi", yaxis_title="Aktual",
        height=460, margin=dict(l=20, r=20, t=55, b=20),
    )
    ui.plotly(figure)

    diagonal = np.diag(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(values.sum(axis=0) > 0, diagonal / values.sum(axis=0), np.nan)
        recall = np.where(values.sum(axis=1) > 0, diagonal / values.sum(axis=1), np.nan)
        f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), np.nan)
    per_class = pd.DataFrame({
        "class": row_labels, "support": values.sum(axis=1).astype(int),
        "precision": precision, "recall": recall, "f1": f1,
    })
    st.caption("Metrik per kelas dihitung langsung dari confusion matrix tersimpan.")
    metrics = per_class.round(4)
    ui.dataframe(metrics, hide_index=True)
    ui.download_frame(
        metrics,
        "Unduh metrik per kelas (CSV)",
        f"{folder.name}_per_class.csv",
        key=f"confusion_metrics_{folder.name}",
    )


def _predictions(folder):
    path = folder / "predictions.csv"
    if not path.is_file():
        return
    frame = data.csv(path)
    ui.dataframe(frame.head(200))
    st.caption(f"{len(frame):,} baris prediksi out-of-fold.")
    ui.download_button(path, "Unduh prediksi", path.name)


def _classification(dataset, metrics):
    rows = metrics.loc[(metrics["dataset"] == dataset) & metrics["accuracy"].notna()].copy()
    if rows.empty:
        st.info("Tidak ada metrik klasifikasi tersimpan untuk dataset ini.")
    else:
        ui.section("Ringkasan metrik klasifikasi", "Semua skor berasal dari evaluasi tersimpan.")
        columns = ["stage", "feature_set", "model", "accuracy", "precision_macro", "recall_macro", "F1_macro", "validation"]
        display = rows[[column for column in columns if column in rows.columns]].copy()
        display["stage"] = display["stage"].map(
            lambda value: STAGE_LABELS.get(str(value), str(value))
        )
        display["model"] = display["model"].map(
            lambda value: MODEL_LABELS.get(str(value), str(value).upper())
        )
        display = display.rename(columns={
            "stage": "Tahap", "feature_set": "Fitur", "model": "Model",
            "accuracy": "Akurasi", "precision_macro": "Precision",
            "recall_macro": "Recall", "F1_macro": "F1 makro", "validation": "Validasi",
        })
        export = display.round(4)
        ui.dataframe(
            export,
            hide_index=True,
            column_config={
                "Akurasi": st.column_config.ProgressColumn("Akurasi", min_value=0, max_value=1, format="%.3f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                "F1 makro": st.column_config.ProgressColumn("F1 makro", min_value=0, max_value=1, format="%.3f"),
            },
        )
        ui.download_frame(
            export,
            "Unduh metrik klasifikasi (CSV)",
            f"{dataset}_klasifikasi.csv",
            key=f"classification_metrics_{dataset}",
        )

    experiments = data.experiments(dataset, "classification")
    if not experiments:
        st.info("Tidak ada eksperimen klasifikasi tersimpan. Lihat tab Keterbatasan untuk alasannya.")
        return
    folder = st.selectbox(
        "Pilih eksperimen klasifikasi",
        experiments,
        format_func=lambda path: experiment_label(path.name),
        key=f"cls_experiment_{dataset}",
        help="Label menunjukkan tahap, domain fitur, dan model.",
    )
    ui.section("Confusion matrix dan prediksi", experiment_label(folder.name))
    _confusion(folder)
    _predictions(folder)


def _regression(dataset, metrics):
    rows = metrics.loc[(metrics["dataset"] == dataset) & metrics["RMSE"].notna()].copy()
    if rows.empty:
        st.info("Tidak ada metrik regresi tersimpan untuk dataset ini.")
    else:
        ui.section("Ringkasan metrik regresi", "MAE dan RMSE mengikuti satuan target asli.")
        columns = ["stage", "model", "target", "MAE", "RMSE", "R2", "validation"]
        display = rows[[column for column in columns if column in rows.columns]].copy()
        display["stage"] = display["stage"].map(
            lambda value: STAGE_LABELS.get(str(value), str(value))
        )
        display["model"] = display["model"].map(
            lambda value: MODEL_LABELS.get(str(value), str(value).upper())
        )
        display["target"] = display["target"].map(
            lambda value: target_label(dataset, value)
        )
        display = display.rename(columns={
            "stage": "Tahap", "model": "Model", "target": "Target",
            "validation": "Validasi",
        })
        export = display.round(4)
        ui.dataframe(
            export,
            hide_index=True,
            column_config={
                "R2": st.column_config.ProgressColumn("R²", min_value=-1, max_value=1, format="%.3f"),
            },
        )
        ui.download_frame(
            export,
            "Unduh metrik regresi (CSV)",
            f"{dataset}_regresi.csv",
            key=f"regression_metrics_{dataset}",
        )

    experiments = data.experiments(dataset, "regression")
    if not experiments:
        st.info("Tidak ada eksperimen regresi tersimpan untuk dataset ini.")
        return
    folder = st.selectbox(
        "Pilih eksperimen regresi",
        experiments,
        format_func=lambda path: experiment_label(path.name),
        key=f"reg_experiment_{dataset}",
        help="Label menunjukkan tahap, domain fitur, dan model.",
    )
    path = folder / "predictions.csv"
    if not path.is_file():
        st.info("File prediksi regresi tidak ditemukan.")
        return
    frame = data.csv(path)
    targets = sorted(
        [int(column.split("_")[1]) for column in frame.columns if column.startswith("actual_")],
    )
    if not targets:
        st.info("Kolom target tidak ditemukan pada hasil regresi.")
        return
    target = st.selectbox(
        "Pilih target",
        targets,
        format_func=lambda value: target_label(dataset, value),
        key=f"reg_target_{dataset}",
    )
    actual = frame[f"actual_{target}"].to_numpy(float)
    predicted = frame[f"predicted_{target}"].to_numpy(float)
    residual = actual - predicted
    target_name = target_label(dataset, target)
    left, right = st.columns(2)
    with left:
        figure = px.scatter(
            x=actual, y=predicted, labels={"x": "Aktual", "y": "Prediksi"},
            title=f"Aktual vs prediksi · {target_name}",
            color_discrete_sequence=[PALETTE[0]],
        )
        low, high = float(np.nanmin(actual)), float(np.nanmax(actual))
        figure.add_trace(go.Scatter(
            x=[low, high], y=[low, high], mode="lines", name="y = x",
            line=dict(dash="dash", color=PALETTE[1]),
        ))
        figure.update_layout(
            height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        ui.plotly(figure)
    with right:
        figure = px.scatter(
            x=predicted, y=residual, labels={"x": "Prediksi", "y": "Residual"},
            title=f"Residual · {target_name}",
            color_discrete_sequence=[PALETTE[3]],
        )
        figure.add_hline(y=0, line_dash="dash", line_color=PALETTE[1])
        figure.update_layout(
            height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        ui.plotly(figure)
    ui.dataframe(frame.head(200))
    ui.download_button(path, "Unduh prediksi regresi", path.name)


def render(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Model dan Evaluasi",
        "Metrik, confusion matrix, prediksi out-of-fold, dan residual dari hasil tersimpan.",
        eyebrow="ANALITIK · MODEL",
        badges=[f"{meta['package']} · {meta['name']}", "Out-of-fold", "Evaluasi tersimpan"],
    )
    ui.note(DATASETS[dataset]["caveat"])
    metrics = data.result("model_metrics.csv")
    if metrics is None:
        st.error("results/model_metrics.csv tidak ditemukan.")
        return

    classification, regression, limitations = st.tabs(["Klasifikasi", "Regresi", "Keterbatasan"])
    with classification:
        _classification(dataset, metrics)
    with regression:
        _regression(dataset, metrics)
    with limitations:
        frame = data.result("model_limitations.csv")
        if frame is None or frame.empty:
            st.info("File keterbatasan model tidak tersedia.")
        else:
            selected = frame.loc[frame["dataset"] == dataset]
            if selected.empty:
                st.info("Tidak ada catatan keterbatasan khusus untuk dataset ini.")
            else:
                ui.dataframe(selected, hide_index=True)
            with st.expander("Semua catatan keterbatasan"):
                ui.dataframe(frame, hide_index=True)
    st.warning(
        "Skor mengikuti strategi validasi pada kolom validation. Jangan menafsirkan skor eksploratif "
        "sebagai performa generalisasi final, terutama untuk CV per rekaman."
    )
