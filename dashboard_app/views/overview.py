import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import data, ui
from ..config import DATA, DATASETS, FIGURES, PALETTE, REPORTS, STAGES, STAGE_LABELS


def _coverage_matrix():
    coverage = data.coverage()
    if coverage is None or coverage.empty:
        return None
    coverage["cell"] = coverage["available"].astype(int).astype(str) + " / " + coverage["total"].astype(int).astype(str)
    matrix = coverage.pivot(index="dataset", columns="stage", values="cell")
    matrix = matrix.reindex(index=[key for key in DATASETS if key in matrix.index])
    matrix = matrix.reindex(columns=[stage for stage in STAGES if stage in matrix.columns])
    matrix.index = [DATASETS[key]["name"] for key in matrix.index]
    matrix.columns = [STAGE_LABELS.get(stage, stage) for stage in matrix.columns]
    return matrix.fillna("-")


def render(dataset):
    meta = DATASETS[dataset]
    ui.page(
        "Ringkasan dan Kesehatan Data",
        "Ringkasan hasil pengolahan nyata, ketersediaan output, dan status validasi.",
        eyebrow="RINGKASAN PROYEK",
        badges=[
            f"{meta['package']} · {meta['name']}",
            "Replay read-only",
            "8 dataset · 5.048 rekaman",
        ],
    )

    inventory = data.report("inventory")
    features = list((DATA / "features").glob("*/*.csv"))
    figures = list(FIGURES.rglob("*.png")) if FIGURES.exists() else []
    metrics = data.result("model_metrics.csv")
    state = data.integrity_state()

    columns = st.columns(4)
    columns[0].metric("Dataset", len(data.datasets_present()))
    columns[1].metric("Rekaman", f"{len(inventory):,}" if inventory is not None else "0")
    columns[2].metric("Output NPZ nyata", f"{state['listed_outputs']:,}" if state else "0")
    columns[3].metric("Baris manifest", f"{state['manifest_rows']:,}" if state else "0")

    columns = st.columns(4)
    columns[0].metric("Matriks fitur", f"{len(features):,} CSV")
    columns[1].metric("Gambar", f"{len(figures):,} PNG")
    columns[2].metric("Baris metrik/model", f"{len(metrics):,}" if metrics is not None else "0")
    columns[3].metric("Dataset terpilih", DATASETS[dataset]["name"])

    ui.section("Status integritas", "Pemeriksaan output di disk dan ketersediaan sumber raw.")
    if state is None:
        st.error("Manifest tidak tersedia.")
    else:
        left, right = st.columns(2)
        with left:
            if not state["missing"]:
                st.success(f"{state['listed_outputs']:,} output manifest ditemukan di disk.")
            else:
                st.error(f"{len(state['missing']):,} output manifest hilang.")
                with st.expander("Daftar output hilang"):
                    st.write(state["missing"][:200])
        with right:
            if state["raw_expected"] == 0:
                st.info("Tidak ada sumber raw yang tercatat.")
            elif state["raw_present"] == state["raw_expected"]:
                st.success(f"Raw asli tersedia: {state['raw_present']:,}/{state['raw_expected']:,} sumber.")
            else:
                st.warning(
                    f"Raw asli tersedia: {state['raw_present']:,}/{state['raw_expected']:,} sumber. "
                    "Tab Data Mentah (Raw) berisi instruksi pemulihan; cleaned tidak dipakai sebagai pengganti raw."
                )

    validation = data.result("validation/python_tests.csv")
    manifest_check = data.result("validation/manifest_integrity.json")
    raw_check = data.result("validation/raw_integrity.json")
    columns = st.columns(3)
    if validation is not None:
        passed = int((validation["status"] == "PASS").sum())
        columns[0].metric("Tes DSP Python", f"{passed}/{len(validation)} PASS")
    if manifest_check is not None:
        columns[1].metric("Manifest", manifest_check.get("status", "n/a"))
    if raw_check is not None:
        columns[2].metric("CRC raw (historis)", raw_check.get("status", "n/a"))

    ui.section(
        "Ketersediaan output per tahap",
        "Batang biru adalah output nyata; batang abu-abu adalah tahap Not Applicable.",
    )
    counts = data.stage_counts(dataset)
    if counts.empty:
        st.info("Dataset ini tidak memiliki baris manifest.")
    else:
        stage_names = [STAGE_LABELS.get(stage, stage) for stage in counts["stage"]]
        figure = go.Figure()
        figure.add_bar(
            x=stage_names,
            y=counts["available"].astype(int),
            name="Tersedia",
            marker_color=PALETTE[0],
        )
        figure.add_bar(
            x=stage_names,
            y=counts["not_applicable"].astype(int),
            name="Not Applicable",
            marker_color="rgba(128, 140, 170, .38)",
        )
        figure.update_layout(
            barmode="stack",
            height=340,
            xaxis_title="Tahap",
            yaxis_title="Jumlah rekaman",
            margin=dict(l=20, r=20, t=25, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=1.1, x=0),
        )
        ui.plotly(figure)

    ui.section(
        "Matriks ketersediaan semua dataset",
        "Setiap sel adalah output nyata / baris manifest. x < y berarti sebagian tahap N/A, bukan file hilang.",
    )
    matrix = _coverage_matrix()
    if matrix is None or matrix.empty:
        st.info("Belum ada data manifest.")
    else:
        ui.dataframe(matrix)

    ui.section(f"Detail dataset · {meta['name']}", meta["axis_note"])
    if counts.empty:
        st.info("Dataset ini tidak memiliki baris manifest.")
    else:
        detail = counts.copy()
        detail["stage"] = detail["stage"].map(lambda value: STAGE_LABELS.get(value, value))
        detail = detail.rename(
            columns={
                "stage": "Tahap",
                "expected": "Baris manifest",
                "available": "Tersedia",
                "not_applicable": "N/A",
            }
        )
        ui.dataframe(detail, hide_index=True)

    summary = data.report("dataset_summary")
    if summary is not None:
        rows = summary.loc[summary["dataset"] == dataset]
        if not rows.empty:
            first = rows.iloc[0]
            left, right, third = st.columns(3)
            left.metric("Rekaman", f"{int(first['records']):,}")
            right.metric("Total baris", f"{int(first['rows']):,}")
            third.metric("Kanal", f"{int(first['channels_min'])}-{int(first['channels_max'])}")
            st.caption(f"Sumbu: {DATASETS[dataset]['axis_note']}")

    ui.note(DATASETS[dataset]["caveat"])

    with st.expander("Provenance dan cakupan analitik"):
        st.write("Manifest:", str(REPORTS / "processing_manifest.csv"))
        st.write("Dataset terdaftar:", ", ".join(DATASETS[key]["name"] for key in data.datasets_present()))
        pca = data.pca_stages(dataset)
        st.write("PCA tersedia:", ", ".join(path.name for path in pca) if pca else "tidak ada")
        for task in ("classification", "regression"):
            found = data.experiments(dataset, task)
            st.write(f"{task}:", ", ".join(path.name for path in found) if found else "tidak ada")
        st.caption(
            "Dashboard bersifat read-only. Tidak ada perhitungan ulang sinyal, tidak ada data dummy, "
            "dan tidak ada fallback dari raw ke cleaned."
        )
