import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from .. import data, ui
from ..config import DATASETS, RAW_ROOT, ROOT


def _preview(path):
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            frame = pd.read_csv(path, nrows=200, low_memory=False)
            ui.dataframe(frame)
        elif suffix in (".xlsx", ".xls"):
            book = pd.ExcelFile(path)
            sheet = st.selectbox("Sheet", book.sheet_names, key=f"raw_sheet_{path.name}")
            frame = pd.read_excel(path, sheet_name=sheet, nrows=200)
            ui.dataframe(frame)
        elif suffix == ".txt":
            frame = pd.read_csv(
                path, sep=r"\s+", header=None, nrows=200,
                encoding_errors="replace", low_memory=False,
            )
            ui.dataframe(frame)
        elif suffix in (".h5", ".hdf5"):
            import h5py
            with h5py.File(path, "r") as handle:
                rows = []
                for key in list(handle.keys())[:40]:
                    value = handle[key]
                    rows.append({"object": key, "shape": getattr(value, "shape", "group")})
                ui.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Struktur HDF5 ditampilkan tanpa memuat seluruh isi file.")
        else:
            st.info(f"Format {suffix or 'tanpa ekstensi'} belum didukung untuk pratinjau.")
    except Exception as exc:
        st.warning(f"Pratinjau gagal: {exc}")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_label(value):
    path = Path(value)
    return f"{path.name}  ·  {path.parent.name}"


def render(dataset):
    meta = DATASETS[dataset]
    sources = data.raw_sources(dataset)
    archive = data.archive_for(dataset)
    present = [item for item in sources if item["exists"]]
    ui.page(
        "Data Mentah (Raw)",
        "Pratinjau file asli dan verifikasi sumber. Cleaned tidak pernah dipakai sebagai pengganti raw.",
        eyebrow="SUMBER DATA",
        badges=[
            f"{meta['package']} · {meta['name']}",
            f"{len(present):,} / {len(sources):,} sumber tersedia",
            "Raw asli",
        ],
    )

    columns = st.columns(3)
    columns[0].metric("Sumber data unik", f"{len(sources):,}")
    columns[1].metric("Tersedia di disk", f"{len(present):,}")
    columns[2].metric("File arsip (inventaris)", f"{len(archive):,}")

    if not sources:
        st.info("Manifest tidak mencatat sumber raw untuk dataset ini.")
        return

    if not present:
        st.warning(
            f"Folder raw belum tersedia. Diharapkan {len(sources):,} sumber di: {RAW_ROOT}"
        )
        ui.section("Pemulihan data asli", "Ekstrak ZIP asli, lalu muat ulang cache dashboard.")
        st.markdown(
            "1. Ekstrak ZIP dataset asli sehingga terbentuk `data/raw/Datasets/<folder dataset>`.\n"
            "2. Jangan mengekstrak ZIP di dalam folder ZIP lain tanpa memastikan lokasi.\n"
            "3. Klik **Muat ulang cache data** di sidebar. Pratinjau akan membaca file asli; "
            "cleaned tidak digunakan sebagai fallback."
        )
        st.code(
            'Expand-Archive -LiteralPath "<path\\Datasets.zip>" '
            f'-DestinationPath "{RAW_ROOT.parent}"',
            language="powershell",
        )
        with st.expander("Contoh path yang diharapkan"):
            st.write([item["source"] for item in sources[:20]])
        with st.expander("Inventaris arsip yang tercatat saat pengolahan"):
            if archive.empty:
                st.info("Tidak ada baris arsip untuk dataset ini.")
            else:
                info = archive.copy()
                info["bytes"] = pd.to_numeric(info["bytes"], errors="coerce")
                ui.dataframe(info.assign(sha256=info["sha256"].str[:16] + "...").head(200))
                st.caption(f"Total {len(archive):,} file / {int(info['bytes'].sum()):,} byte.")
        return

    if len(present) < len(sources):
        st.warning(f"{len(sources) - len(present):,} sumber belum ada di disk.")

    labels = [item["source"] for item in present]
    chosen = st.selectbox(
        "Pilih file sumber",
        labels,
        format_func=_raw_label,
        key=f"raw_file_{dataset}_{len(present)}",
        help="Gunakan pencarian untuk memilih file. Nama folder induk ditampilkan untuk membedakan file.",
    )
    path = RAW_ROOT / chosen
    st.caption(
        f"Path: {path.relative_to(ROOT)}  ·  Ukuran aktual: {path.stat().st_size:,} byte"
    )

    expected = archive.loc[archive["source"].astype(str) == chosen] if not archive.empty else archive
    if not expected.empty:
        row = expected.iloc[0]
        st.caption(f"Ukuran tercatat: {int(row['bytes']):,} byte  ·  SHA256: {row['sha256']}")
        if st.button("Verifikasi SHA256 file ini", key=f"verify_{dataset}", type="primary"):
            with st.spinner("Menghitung SHA256..."):
                actual = _sha256(path)
            if actual == row["sha256"]:
                st.success("SHA256 cocok dengan inventaris arsip.")
            else:
                st.error(f"SHA256 berbeda. Aktual: {actual}")

    ui.section("Pratinjau file terpilih", "Maksimal 200 baris; file asli tidak diubah.")
    _preview(path)
