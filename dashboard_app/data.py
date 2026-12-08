import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .config import (
    DATA, DATASETS, FEATURE_ORDER, MANIFEST_COLUMNS, MODEL_TASKS,
    RAW_PREFIX, RAW_ROOT, REPORTS, RESULTS, ROOT, STAGES,
)


def _mtime(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def natural_key(value):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", str(value))
    )


_STAGE_ORDER = {
    "raw": 0, "fused_raw": 0,
    "cleaned": 1, "fused_cleaned": 1,
    "filtered": 2, "fused_filtered": 2,
    "windows": 3,
}


def stage_key(value):
    text = str(value)
    for stage in ("fused_filtered", "fused_cleaned", "fused_raw", "windows", "filtered", "cleaned", "raw"):
        if text == stage or text.startswith(f"{stage}_"):
            return (_STAGE_ORDER[stage], natural_key(text))
    return (len(_STAGE_ORDER), natural_key(text))


def experiment_key(value):
    text = str(value)
    parts = text.split("_")
    if text.startswith("fused_") and len(parts) >= 4:
        stage, feature, model = "_".join(parts[:2]), parts[2], parts[-1]
    else:
        stage, feature, model = parts[0], (parts[1] if len(parts) > 2 else ""), parts[-1]
    feature_rank = {"time": 0, "fourier": 1}.get(feature, 9)
    model_rank = {"knn": 0, "lda": 1, "ridge": 2}.get(model, 9)
    return (
        _STAGE_ORDER.get(stage, len(_STAGE_ORDER)),
        feature_rank,
        model_rank,
        natural_key(text),
    )


def safe_path(relative):
    if relative is None:
        return None
    text = str(relative).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        path = (ROOT / text).resolve()
        path.relative_to(ROOT)
    except (OSError, ValueError):
        return None
    return path


@st.cache_data(show_spinner=False)
def _read_table(path, mtime):
    return pd.read_csv(path, low_memory=False)


def table(path):
    path = Path(path)
    if not path.is_file():
        return None
    return _read_table(str(path), _mtime(path))


def report(name):
    return table(REPORTS / f"{name}.csv")


def result(name):
    return table(RESULTS / name)


@st.cache_data(show_spinner=False)
def _manifest(path, mtime):
    frame = pd.read_csv(path, low_memory=False)
    for column in MANIFEST_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    frame["record"] = frame["record"].fillna("").astype(str)
    frame["output"] = frame["output"].fillna("").astype(str)
    frame["source"] = frame["source"].fillna("").astype(str)
    frame["parameters"] = frame["parameters"].fillna("").astype(str)
    frame["method"] = frame["method"].fillna("").astype(str)
    frame["axis_unit"] = frame["axis_unit"].fillna("").astype(str)
    frame["has_output"] = frame["output"].str.strip().ne("")
    return frame


def manifest():
    path = REPORTS / "processing_manifest.csv"
    if not path.is_file():
        return None
    return _manifest(str(path), _mtime(path))


def datasets_present():
    frame = manifest()
    if frame is None:
        return []
    present = set(frame["dataset"].dropna().astype(str))
    return [key for key in DATASETS if key in present]


def dataset_frame(dataset):
    frame = manifest()
    if frame is None:
        return pd.DataFrame()
    return frame.loc[frame["dataset"] == dataset]


def records(dataset, stage=None):
    frame = dataset_frame(dataset)
    if frame.empty:
        return []
    if stage:
        frame = frame.loc[(frame["stage"] == stage) & frame["has_output"]]
    return sorted(frame["record"].dropna().astype(str).unique().tolist(), key=natural_key)


def record_labels(dataset):
    inventory = report("inventory")
    if inventory is None or inventory.empty:
        return {}
    rows = inventory.loc[inventory["dataset"] == dataset]
    labels = {}
    for _, row in rows.iterrows():
        record = str(row.get("record", ""))
        if not record:
            continue
        parts = [record]
        rows_value = pd.to_numeric(row.get("rows"), errors="coerce")
        if pd.notna(rows_value):
            parts.append(f"{int(rows_value):,} baris")
        try:
            channel_count = len(json.loads(row.get("channels") or "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            channel_count = 0
        if channel_count:
            parts.append(f"{channel_count} kanal")
        label = row.get("label")
        if pd.notna(label) and str(label).strip() not in ("", "nan", record):
            parts.append(str(label).strip())
        labels[record] = "  ·  ".join(parts)
    return labels


def stage_status(dataset, record, stage):
    frame = dataset_frame(dataset)
    rows = frame.loc[(frame["record"] == record) & (frame["stage"] == stage)]
    if rows.empty:
        return "absent", None, None
    real = rows.loc[rows["has_output"]]
    if real.empty:
        return "not_applicable", rows.iloc[0], None
    row = real.iloc[0]
    path = safe_path(row["output"])
    if path is None or not path.is_file():
        return "missing", row, path
    return "available", row, path


def stage_counts(dataset):
    frame = dataset_frame(dataset)
    if frame.empty:
        return pd.DataFrame(columns=["stage", "expected", "available", "not_applicable"])
    grouped = frame.groupby("stage", dropna=False).agg(
        expected=("record", "count"),
        available=("has_output", "sum"),
    )
    grouped["not_applicable"] = grouped["expected"] - grouped["available"]
    order = [stage for stage in STAGES if stage in grouped.index]
    return grouped.loc[order].reset_index()


def parse_params(row):
    if row is None:
        return {}
    try:
        value = json.loads(row.get("parameters") or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


@st.cache_data(show_spinner=False, max_entries=24)
def _npz(path, mtime):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def npz(path):
    path = Path(path)
    return _npz(str(path), _mtime(path))


@st.cache_data(show_spinner=False)
def csv(path, nrows=None):
    path = Path(path)
    return pd.read_csv(path, nrows=nrows, low_memory=False)


@st.cache_data(show_spinner=False)
def text(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


@st.cache_data(show_spinner=False)
def _bytes(path, mtime):
    return Path(path).read_bytes()


def file_bytes(path):
    path = Path(path)
    return _bytes(str(path), _mtime(path))


@st.cache_data(show_spinner=False)
def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def axis_for(arrays, length):
    axis = arrays.get("axis")
    if isinstance(axis, np.ndarray) and axis.ndim == 1 and len(axis) == length:
        return axis
    return np.arange(length)


def labels_for(arrays, width):
    for key in ("channels", "names"):
        values = arrays.get(key)
        if isinstance(values, np.ndarray) and values.ndim == 1 and len(values) == width:
            return [str(value) for value in values]
    return [f"Channel {index + 1:02d}" for index in range(width)]


def channel_names(dataset, record, width):
    inventory = report("inventory")
    if inventory is not None:
        rows = inventory.loc[(inventory["dataset"] == dataset) & (inventory["record"].astype(str) == record)]
        if not rows.empty:
            try:
                names = json.loads(rows.iloc[0]["channels"])
            except (TypeError, ValueError, json.JSONDecodeError):
                names = None
            if isinstance(names, list) and len(names) == width:
                return [str(name) for name in names]
    return [f"Channel {index + 1:02d}" for index in range(width)]


def matrix(arrays, key):
    value = np.asarray(arrays[key])
    if value.ndim == 1:
        value = value[:, None]
    return value


def feature_files(dataset):
    folder = DATA / "features" / dataset
    files = sorted(folder.glob("*.csv"), key=lambda path: natural_key(path.stem)) if folder.exists() else []
    order = {name: index for index, name in enumerate(FEATURE_ORDER)}
    return sorted(files, key=lambda path: (order.get(path.stem, len(order)), natural_key(path.stem)))


def pca_stages(dataset):
    folder = RESULTS / "pca" / dataset
    if not folder.exists():
        return []
    return sorted(
        [path for path in folder.iterdir() if (path / "scores.csv").is_file()],
        key=lambda path: stage_key(path.name),
    )


def experiments(dataset, task):
    folder = RESULTS / task / dataset
    if not folder.exists():
        return []
    return sorted(
        [path for path in folder.iterdir() if path.is_dir()],
        key=lambda path: experiment_key(path.name),
    )


def raw_sources(dataset):
    frame = dataset_frame(dataset)
    if frame.empty:
        return []
    sources = sorted(frame["source"].dropna().astype(str).unique().tolist(), key=natural_key)
    return [
        {"source": source, "path": RAW_ROOT / source, "exists": (RAW_ROOT / source).is_file()}
        for source in sources
    ]


def archive_for(dataset):
    frame = report("archive_inventory")
    if frame is None:
        return pd.DataFrame(columns=["source", "bytes", "sha256"])
    groups = frame["source"].astype(str).str.split("/").str[0]
    mapped = groups.map(RAW_PREFIX)
    return frame.loc[mapped == dataset]


@st.cache_data(show_spinner="Memeriksa integritas output...")
def integrity(manifest_mtime, raw_mtime):
    frame = _manifest(str(REPORTS / "processing_manifest.csv"), manifest_mtime)
    real = frame.loc[frame["has_output"]]
    missing = [output for output in real["output"] if not (ROOT / output).is_file()]
    sources = sorted(frame["source"].dropna().astype(str).unique().tolist(), key=natural_key)
    raw_expected = len(sources)
    raw_present = sum(1 for source in sources if (RAW_ROOT / source).is_file())
    return {
        "manifest_rows": int(len(frame)),
        "listed_outputs": int(len(real)),
        "missing": missing,
        "raw_expected": raw_expected,
        "raw_present": raw_present,
    }


def integrity_state():
    path = REPORTS / "processing_manifest.csv"
    if not path.is_file():
        return None
    return integrity(_mtime(path), _mtime(RAW_ROOT))


def coverage():
    frame = manifest()
    if frame is None:
        return None
    grouped = frame.groupby(["dataset", "stage"]).agg(
        total=("record", "count"),
        available=("has_output", "sum"),
    )
    return grouped.reset_index()
