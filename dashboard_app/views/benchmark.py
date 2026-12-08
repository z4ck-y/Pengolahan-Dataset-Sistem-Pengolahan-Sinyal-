import plotly.express as px
import streamlit as st

from .. import data, ui
from ..config import PALETTE


def render(dataset):
    ui.page(
        "Benchmark Python vs Rust",
        "Perbandingan waktu implementasi pada sinyal uji. Bukan benchmark pipeline penuh.",
        eyebrow="VALIDASI · BENCHMARK",
        badges=["Python vs Rust", "Sinyal uji", "Lingkungan lokal"],
    )
    python_frame = data.result("benchmark/python_benchmark.csv")
    rust_frame = data.result("benchmark/python_rust.csv")

    ui.section("Benchmark Python", "Median waktu per operasi dan ukuran sinyal.")
    if python_frame is None:
        st.info("results/benchmark/python_benchmark.csv tidak ditemukan.")
    else:
        columns = st.columns(3)
        columns[0].metric("Baris", len(python_frame))
        columns[1].metric("PASS", int((python_frame["status"] == "PASS").sum()))
        columns[2].metric("Operasi", python_frame["operation"].nunique())
        ui.dataframe(python_frame, hide_index=True)
        frame = python_frame.copy()
        frame["median_s"] = frame["median_s"].astype(float)
        operations = sorted(frame["operation"].astype(str).unique())
        chosen = st.multiselect(
            "Filter operasi",
            operations,
            default=operations,
            key="benchmark_python_operations",
            help="Klik untuk menyembunyikan atau menampilkan operasi tertentu.",
        )
        frame = frame.loc[frame["operation"].astype(str).isin(chosen)]
        if frame.empty:
            st.info("Pilih minimal satu operasi.")
        else:
            figure = px.line(
                frame, x="N", y="median_s", color="operation", markers=True,
                title="Median waktu Python",
                color_discrete_sequence=PALETTE,
            )
            figure.update_yaxes(type="log", title="Detik (log)")
            figure.update_layout(
                height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=1.12, x=0),
            )
            ui.plotly(figure)

    ui.section("Perbandingan lintas bahasa", "Speedup Rust terhadap Python pada sinyal uji yang sama.")
    if rust_frame is None:
        st.info("results/benchmark/python_rust.csv tidak ditemukan.")
    elif "speedup" not in rust_frame.columns or rust_frame["speedup"].isna().all():
        st.warning("Benchmark Rust belum dijalankan pada lingkungan ini.")
        ui.dataframe(rust_frame, hide_index=True)
    else:
        frame = rust_frame.copy()
        for column in ("speedup", "python_s", "rust_s", "absolute_error", "relative_error"):
            if column in frame.columns:
                frame[column] = frame[column].astype(float)
        display = frame.rename(columns={
            "operation": "Operasi", "speedup": "Speedup (x)",
            "python_s": "Python (s)", "rust_s": "Rust (s)",
            "absolute_error": "Galat absolut", "relative_error": "Galat relatif",
            "status": "Status",
        })
        ui.dataframe(
            display,
            hide_index=True,
            column_config={
                "Speedup (x)": st.column_config.NumberColumn("Speedup (x)", format="%.2f"),
                "Python (s)": st.column_config.NumberColumn("Python (s)", format="%.4f"),
                "Rust (s)": st.column_config.NumberColumn("Rust (s)", format="%.4f"),
            },
        )
        ordered = frame.sort_values("speedup")
        figure = px.bar(
            ordered, x="speedup", y="operation", text="speedup",
            orientation="h", title="Speedup Rust terhadap Python",
            color_discrete_sequence=[PALETTE[1]],
        )
        figure.update_traces(texttemplate="%{text:.2f}x", textposition="outside")
        figure.update_layout(
            xaxis_title="Percepatan (x)", yaxis_title="Operasi", height=420,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        ui.plotly(figure)
        st.caption(
            "Python memakai loop murni pada beberapa operasi, sehingga speedup besar tidak otomatis "
            "berarti pipeline Rust lebih cepat secara keseluruhan."
        )

    ui.section("Cakupan validasi", "Tes numerik yang mendasari implementasi benchmark.")
    tests = data.result("validation/python_tests.csv")
    if tests is not None:
        columns = st.columns(3)
        columns[0].metric("Tes numerik", len(tests))
        columns[1].metric("PASS", int((tests["status"] == "PASS").sum()))
        columns[2].metric("Galat maks", f"{float(tests['max_abs_error'].max()):.2e}")
    ui.note(
        "Rust belum dipakai untuk memproses delapan dataset utama. Benchmark memakai sinyal uji yang sama "
        "dan memverifikasi galat numerik."
    )
