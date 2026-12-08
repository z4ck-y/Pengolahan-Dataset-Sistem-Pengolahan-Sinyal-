from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
RAW_ROOT = DATA / "raw" / "Datasets"

STAGES = ["cleaned", "preprocessed", "combined", "convolved", "filtered", "frequency"]
STAGE_LABELS = {
    "raw": "Raw",
    "cleaned": "Cleaned",
    "preprocessed": "Preprocessed",
    "combined": "Kombinasi",
    "convolved": "Konvolusi",
    "filtered": "Filtered",
    "frequency": "Frekuensi",
    "windows": "Jendela 30 menit",
    "cycles": "Siklus",
    "fused_raw": "Fusi raw",
    "fused_cleaned": "Fusi cleaned",
    "fused_filtered": "Fusi filtered",
}

# Urutan P1-P8 mengikuti bab proyek, bukan alfabet.
DATASETS = {
    "beef": {
        "name": "Beef cuts",
        "package": "P1",
        "axis_note": "Sumbu waktu dalam menit; filter/FFT memakai cycles/menit.",
        "caveat": "Label jendela 30 menit memakai label menit terakhir; CV leave-one-cut-out.",
    },
    "pork": {
        "name": "Pork adulteration",
        "package": "P2",
        "axis_note": "Sumbu indeks tersimpan; tidak ada sampling fisik terverifikasi.",
        "caveat": "CV per rekaman, bukan per spesimen; hasil bersifat eksploratif.",
    },
    "explosives": {
        "name": "Mixed explosives",
        "package": "P3",
        "axis_note": "Sumbu waktu 1 detik; data sudah diaugmentasi.",
        "caveat": "Tidak ada model independen karena parent ID tidak tersedia.",
    },
    "polymer": {
        "name": "Polymer / IDA",
        "package": "P4",
        "axis_note": "Sumbu 30 detik per sampel; 47 siklus nominal 80 sampel.",
        "caveat": "Label uap per siklus tidak tersedia; hanya analisis deskriptif.",
    },
    "staircase": {
        "name": "Staircase",
        "package": "P5",
        "axis_note": "Sumbu tegangan heater 2.6-5.4 V; spektrum cycles/V.",
        "caveat": "CV per rekaman; belum ada validasi independen.",
    },
    "calibration": {
        "name": "Calibration chemicals",
        "package": "P6",
        "axis_note": "Sumbu detik bila timestamp seragam; 118 dari 419 rekaman memenuhi syarat filter/FFT.",
        "caveat": "Akurasi leave-batch-out rendah; sentinel -5000 dimasking, nilai <= -1000 hanya ditandai.",
    },
    "nh3h2": {
        "name": "NH3 / H2",
        "package": "P7",
        "axis_note": "Sumbu indeks tersimpan; unit konsentrasi tidak dinyatakan di dokumentasi.",
        "caveat": "Ridge dua target dengan leave-one-condition-out (35 kondisi).",
    },
    "fruit": {
        "name": "Fruit / MOS & NIR",
        "package": "P8",
        "axis_note": "Sumbu detik per segmen; tidak ada FFT temporal langsung.",
        "caveat": "Fusi late-fusion per objek/tanggal; label ambigu dibuang dari evaluasi.",
    },
}

FEATURE_LABELS = {
    "raw": "Raw",
    "cleaned": "Cleaned",
    "filtered": "Filtered",
    "windows": "Jendela 30 menit",
    "cycles": "Siklus 80 sampel",
    "fused_raw": "Fusi gas + NIR · raw",
    "fused_cleaned": "Fusi gas + NIR · cleaned",
    "fused_filtered": "Fusi gas + NIR · filtered",
}

MODEL_LABELS = {"knn": "KNN", "lda": "LDA", "ridge": "Ridge"}
TARGET_LABELS = {
    "beef": {0: "TVC"},
    "nh3h2": {0: "Gas A", 1: "Gas B"},
}

PALETTE = [
    "#4F6BED", "#12A594", "#E0A458", "#D95F7A",
    "#7E6BDB", "#2C9BC4", "#8C9B3E", "#C86B3C",
]

FEATURE_ORDER = [
    "raw", "cleaned", "filtered", "windows", "cycles",
    "fused_raw", "fused_cleaned", "fused_filtered",
]

MODEL_TASKS = ("classification", "regression")

RAW_PREFIX = {
    "Dataset for electronic nose from various beef cuts": "beef",
    "The dataset for pork adulteration from electronic nose system": "pork",
    "NH3H2 Gas mixture dataset for Electronic Nose system": "nh3h2",
    "Mixed explosives dataset": "explosives",
    "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation": "polymer",
    "Staircase thermal modulation artificial OB dataset": "staircase",
    "Calibration chemicals selection for electronic noses based on Silhouette coefficient": "calibration",
    "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables": "fruit",
}

MANIFEST_COLUMNS = [
    "dataset", "record", "source", "stage", "method", "parameters", "output",
    "samples", "axis_unit", "validation", "version", "module_reference", "input_file",
]


def dataset_label(key):
    meta = DATASETS.get(key, {})
    return f"{meta.get('package', '')} · {meta.get('name', key)}".strip(" ·")


def feature_label(stem):
    return FEATURE_LABELS.get(stem, STAGE_LABELS.get(stem, stem.replace("_", " ").title()))


def experiment_label(name):
    parts = str(name).split("_")
    if name.startswith("fused_") and len(parts) >= 4:
        stage, feature, model = "_".join(parts[:2]), parts[2], parts[-1]
    else:
        stage, feature, model = parts[0], (parts[1] if len(parts) > 2 else ""), parts[-1]
    stage_label = feature_label(stage)
    feature_label_text = {"time": "Domain waktu", "fourier": "Domain frekuensi"}.get(
        feature, feature.replace("_", " ").title() if feature else ""
    )
    model_label = MODEL_LABELS.get(model, model.upper())
    return " · ".join(part for part in (stage_label, feature_label_text, model_label) if part)


def target_label(dataset, target):
    try:
        name = TARGET_LABELS.get(dataset, {}).get(int(target))
    except (TypeError, ValueError):
        name = None
    return f"{name} (target {target})" if name else f"Target {target}"
