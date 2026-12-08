import streamlit as st

from .. import data, ui
from ..config import RESULTS


def render(dataset):
    ui.page(
        "Validasi dan Integritas",
        "Status tes DSP, integritas manifest, dan pemeriksaan arsip raw.",
        eyebrow="VALIDASI · INTEGRITAS",
        badges=["17 tes DSP", "Manifest", "CRC raw historis"],
    )
    tests = data.result("validation/python_tests.csv")
    if tests is not None:
        columns = st.columns(4)
        columns[0].metric("Tes", len(tests))
        columns[1].metric("PASS", int((tests["status"] == "PASS").sum()))
        columns[2].metric("FAIL", int((tests["status"] == "FAIL").sum()))
        columns[3].metric("Galat maks", f"{float(tests['max_abs_error'].max()):.2e}")
    else:
        st.info("results/validation/python_tests.csv tidak ditemukan.")

    tab_tests, tab_integrity, tab_log = st.tabs(["Tes DSP", "Integritas", "Log pytest"])
    with tab_tests:
        ui.section("Hasil tes numerik", "Perbandingan implementasi terhadap referensi NumPy/SciPy.")
        if tests is not None:
            display = tests.rename(columns={
                "test": "Tes", "status": "Status", "max_abs_error": "Galat absolut maks",
                "tolerance": "Toleransi",
            })
            ui.dataframe(display, hide_index=True)
        else:
            st.info("Hasil tes tidak ditemukan.")

    with tab_integrity:
        left, right = st.columns(2)
        manifest_path = RESULTS / "validation" / "manifest_integrity.json"
        raw_path = RESULTS / "validation" / "raw_integrity.json"
        with left:
            ui.section("Integritas manifest")
            if manifest_path.is_file():
                st.json(data.json_file(manifest_path))
            else:
                st.info("manifest_integrity.json tidak ditemukan.")
        with right:
            ui.section("Integritas CRC raw (historis)")
            if raw_path.is_file():
                st.json(data.json_file(raw_path))
                st.caption(
                    "Angka ini berasal dari pengolahan saat data raw masih tersedia. "
                    "Status saat ini dicek di halaman Ringkasan dan Kesehatan Data serta Data Mentah (Raw)."
                )
            else:
                st.info("raw_integrity.json tidak ditemukan.")

        state = data.integrity_state()
        if state is not None:
            ui.section("Pemeriksaan saat ini", "Dihitung ulang dari manifest dan file di disk.")
            columns = st.columns(3)
            columns[0].metric("Output terdaftar", f"{state['listed_outputs']:,}")
            columns[1].metric("Output hilang", f"{len(state['missing']):,}")
            columns[2].metric("Raw tersedia", f"{state['raw_present']:,}/{state['raw_expected']:,}")
            if state["missing"]:
                with st.expander("Daftar output hilang"):
                    st.write(state["missing"][:200])

    with tab_log:
        log_path = RESULTS / "validation" / "pytest_log.txt"
        ui.section("Log pytest", "Catatan eksekusi tes pada lingkungan ini.")
        if log_path.is_file():
            st.code(data.text(log_path), language=None)
        else:
            st.info("pytest_log.txt tidak ditemukan.")

    ui.note(
        "Tes numerik memverifikasi algoritma DSP terhadap referensi NumPy/SciPy. "
        "Tes ini tidak menjamin reproduksibilitas penuh seluruh pipeline."
    )
