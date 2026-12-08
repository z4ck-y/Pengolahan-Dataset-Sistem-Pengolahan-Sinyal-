import streamlit as st

from . import data, ui
from .config import dataset_label
from .views import benchmark, features, frequency, models, overview, pca, raw, signals, validation


def _guard(renderer, dataset):
    def run():
        try:
            renderer(dataset)
        except Exception as exc:
            st.error(f"Halaman gagal dirender: {exc}")
            st.exception(exc)
    return run


def _sidebar():
    st.sidebar.markdown(
        """
        <div class="enose-brand">
            <div class="enose-brand-kicker">E-Nose · Signal Processing</div>
            <div class="enose-brand-title">Signal Lab</div>
            <div class="enose-brand-sub">Replay hasil pengolahan offline</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    options = data.datasets_present()
    if not options:
        st.sidebar.error("Tidak ada dataset di manifest.")
        st.stop()
    query = st.query_params.get("dataset")
    index = options.index(query) if query in options else 0
    dataset = st.sidebar.selectbox(
        "Dataset",
        options,
        index=index,
        format_func=dataset_label,
        key="dataset_selector",
        help="Urutan mengikuti paket proyek P1-P8, bukan alfabet.",
    )
    if st.query_params.get("dataset") != dataset:
        st.query_params["dataset"] = dataset

    frame = data.dataset_frame(dataset)
    st.sidebar.caption(
        f"{frame['record'].nunique():,} rekaman  ·  {int(frame['has_output'].sum()):,} output nyata"
    )
    state = data.integrity_state()
    if state and state["raw_expected"]:
        raw_text = f"Raw {state['raw_present']:,} / {state['raw_expected']:,} sumber"
        if state["raw_present"] == state["raw_expected"]:
            st.sidebar.caption(f"Raw lengkap  ·  {raw_text}")
        else:
            st.sidebar.caption(f"Raw belum lengkap  ·  {raw_text}")

    with st.sidebar.expander("Tentang tampilan"):
        st.caption(
            "Read-only replay. Dashboard hanya membaca NPZ, CSV, dan metrik tersimpan; "
            "tidak menghitung ulang DSP dan tidak memakai data dummy."
        )
        st.caption("Zoom: scroll pada grafik. Toolbar muncul saat kursor di atas grafik.")

    if st.sidebar.button("Muat ulang cache data", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    return dataset


def main():
    st.set_page_config(
        page_title="ENose SPS | Signal Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ui.inject_css()

    if data.manifest() is None:
        st.error(
            "reports/processing_manifest.csv tidak ditemukan. Jalankan dashboard dari folder "
            "ENose_SPS yang benar."
        )
        st.stop()

    dataset = _sidebar()
    pages = {
        "Eksplorasi": [
            st.Page(_guard(overview.render, dataset), title="Ringkasan dan Kesehatan Data", url_path="ikhtisar", default=True, icon=":material/dashboard:"),
            st.Page(_guard(raw.render, dataset), title="Data Mentah (Raw)", url_path="raw", icon=":material/database:"),
            st.Page(_guard(signals.render_cleaning, dataset), title="Pembersihan Sinyal", url_path="cleaning", icon=":material/cleaning_services:"),
            st.Page(_guard(signals.render_preprocessing, dataset), title="Praproses Sinyal", url_path="preprocessing", icon=":material/tune:"),
            st.Page(_guard(signals.render_filtering, dataset), title="Penyaringan Sinyal", url_path="filtering", icon=":material/filter_alt:"),
            st.Page(_guard(frequency.render, dataset), title="Analisis Frekuensi", url_path="frekuensi", icon=":material/graphic_eq:"),
        ],
        "Analitik": [
            st.Page(_guard(features.render, dataset), title="Ekstraksi Fitur", url_path="fitur", icon=":material/table_view:"),
            st.Page(_guard(pca.render, dataset), title="Analisis Komponen Utama (PCA)", url_path="pca", icon=":material/scatter_plot:"),
            st.Page(_guard(models.render, dataset), title="Model dan Evaluasi", url_path="model", icon=":material/model_training:"),
        ],
        "Validasi": [
            st.Page(_guard(benchmark.render, dataset), title="Benchmark Python vs Rust", url_path="benchmark", icon=":material/speed:"),
            st.Page(_guard(validation.render, dataset), title="Validasi dan Integritas", url_path="validasi", icon=":material/verified:"),
        ],
    }
    st.navigation(pages, position="sidebar").run()
