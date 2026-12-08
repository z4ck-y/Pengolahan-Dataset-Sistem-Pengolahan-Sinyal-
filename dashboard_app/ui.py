import html
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import data
from .config import PALETTE


def inject_css():
    st.markdown(
        """
        <style>
        :root {
            --enose-accent: #4f6bed;
            --enose-teal: #12a594;
            --enose-border: rgba(120, 132, 160, .22);
            --enose-muted: rgba(120, 132, 160, .12);
        }
        .stApp {
            background:
                radial-gradient(900px 420px at 8% -8%, rgba(79, 107, 237, .10), transparent 62%),
                radial-gradient(760px 380px at 96% 0%, rgba(18, 165, 148, .08), transparent 60%);
        }
        .block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1550px}
        .enose-hero {
            position: relative;
            padding: 1.25rem 1.4rem 1.15rem 1.4rem;
            margin: .1rem 0 1.1rem 0;
            border: 1px solid var(--enose-border);
            border-radius: 18px;
            background:
                linear-gradient(135deg, rgba(79, 107, 237, .13), rgba(18, 165, 148, .08) 56%, rgba(224, 164, 88, .08));
            overflow: hidden;
        }
        .enose-hero::after {
            content: "";
            position: absolute;
            right: -70px; top: -90px;
            width: 240px; height: 240px;
            border-radius: 50%;
            background: rgba(79, 107, 237, .10);
            filter: blur(8px);
        }
        .enose-eyebrow {
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .16em;
            text-transform: uppercase;
            color: var(--enose-accent);
        }
        .enose-hero h1 {
            margin: .2rem 0 .25rem 0;
            font-size: 1.85rem;
            line-height: 1.15;
            letter-spacing: -.02em;
        }
        .enose-hero p {margin: 0; opacity: .78; max-width: 900px}
        .enose-badges {display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .75rem}
        .enose-badge {
            display: inline-flex;
            align-items: center;
            gap: .25rem;
            padding: .2rem .58rem;
            border: 1px solid var(--enose-border);
            border-radius: 999px;
            background: rgba(255, 255, 255, .10);
            font-size: .74rem;
            font-weight: 600;
            letter-spacing: .01em;
        }
        div[data-testid="stMetric"] {
            border: 1px solid var(--enose-border);
            border-radius: 14px;
            padding: 14px 15px;
            background: linear-gradient(180deg, rgba(128, 140, 170, .09), rgba(128, 140, 170, .035));
            transition: border-color .15s ease, transform .15s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: rgba(79, 107, 237, .48);
            transform: translateY(-1px);
        }
        div[data-testid="stMetricLabel"] {font-weight: 600; opacity: .78}
        div[data-testid="stMetricValue"] {font-size: 1.55rem; letter-spacing: -.02em}
        [data-testid="stSidebar"] {
            border-right: 1px solid var(--enose-border);
            background:
                linear-gradient(180deg, rgba(79, 107, 237, .07), transparent 32%),
                var(--enose-muted);
        }
        [data-testid="stSidebar"] hr {margin: .6rem 0}
        .enose-brand {padding: .2rem 0 .85rem 0}
        .enose-brand-kicker {
            font-size: .66rem; font-weight: 800; letter-spacing: .18em;
            text-transform: uppercase; color: var(--enose-accent);
        }
        .enose-brand-title {font-size: 1.28rem; font-weight: 750; letter-spacing: -.02em}
        .enose-brand-sub {font-size: .78rem; opacity: .65; margin-top: .1rem}
        .enose-section {
            margin: 1.15rem 0 .55rem 0;
            padding-bottom: .35rem;
            border-bottom: 1px solid var(--enose-border);
        }
        .enose-section-title {font-size: 1.02rem; font-weight: 700; letter-spacing: -.01em}
        .enose-section-caption {font-size: .8rem; opacity: .66; margin-top: .12rem}
        .enose-note {
            border: 1px solid var(--enose-border);
            border-left: 3px solid var(--enose-accent);
            border-radius: 10px;
            padding: .55rem .8rem;
            margin: .35rem 0 .8rem 0;
            background: rgba(79, 107, 237, .07);
            font-size: .88rem;
            opacity: .92;
        }
        div[data-testid="stExpander"] {
            border: 1px solid var(--enose-border);
            border-radius: 12px;
            background: rgba(128, 140, 170, .035);
        }
        div[data-testid="stExpander"] summary {font-weight: 600}
        .stTabs [data-baseweb="tab-list"] {gap: .35rem}
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: .28rem .9rem;
            background: rgba(128, 140, 170, .10);
            border: 1px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(79, 107, 237, .12);
            border-color: rgba(79, 107, 237, .32);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 9px;
            font-weight: 600;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #4f6bed, #12a594);
            border: 0;
        }
        div[data-testid="stSelectbox"] label,
        div[data-testid="stMultiSelect"] label,
        div[data-testid="stRadio"] label,
        div[data-testid="stCheckbox"] label {font-weight: 600}
        div[data-testid="stDataFrame"] {border: 1px solid var(--enose-border); border-radius: 12px}
        div[data-testid="stAlert"] {border-radius: 12px}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page(title, description=None, eyebrow="ENOSE SIGNAL LAB", badges=None):
    chips = "".join(
        f'<span class="enose-badge">{html.escape(str(badge))}</span>'
        for badge in (badges or [])
    )
    description_html = f"<p>{html.escape(str(description))}</p>" if description else ""
    st.markdown(
        f"""
        <div class="enose-hero">
            <div class="enose-eyebrow">{html.escape(str(eyebrow))}</div>
            <h1>{html.escape(str(title))}</h1>
            {description_html}
            {f'<div class="enose-badges">{chips}</div>' if chips else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, caption=None):
    caption_html = (
        f'<div class="enose-section-caption">{html.escape(str(caption))}</div>'
        if caption else ""
    )
    st.markdown(
        f'<div class="enose-section"><div class="enose-section-title">{html.escape(str(title))}</div>'
        f"{caption_html}</div>",
        unsafe_allow_html=True,
    )


def note(text):
    st.markdown(
        f'<div class="enose-note">{html.escape(str(text))}</div>',
        unsafe_allow_html=True,
    )


def empty(title, message):
    st.subheader(title)
    st.info(message)


def record_select(options, key, dataset=None, label="Pilih rekaman", help_text=None):
    if not options:
        st.info("Tidak ada rekaman yang memenuhi syarat untuk tampilan ini.")
        return None
    labels = data.record_labels(dataset) if dataset else {}
    return st.selectbox(
        label,
        options,
        format_func=lambda value: labels.get(str(value), str(value)),
        key=f"record_{key}",
        help=help_text or "Urutan alami; label baris, kanal, dan kelas berasal dari inventory.",
    )


def channel_select(labels, key, maximum=None, label="Kanal yang ditampilkan"):
    default = labels[:min(3, len(labels))]
    chosen = st.multiselect(
        label,
        labels,
        default=default,
        key=f"channels_{key}",
        max_selections=maximum,
        help="Gunakan kolom pencarian untuk memilih kanal; zoom dan hover aktif pada grafik.",
    )
    if not chosen:
        st.info("Pilih minimal satu kanal.")
    else:
        st.caption(f"{len(chosen)} dari {len(labels)} kanal dipilih.")
    return chosen


def _decimate(length, max_points):
    return max(1, int(math.ceil(length / max_points)))


def _style(figure, height=440):
    figure.update_layout(
        height=height,
        colorway=PALETTE,
        font=dict(size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=22, r=18, t=54, b=22),
        hoverlabel=dict(bgcolor="rgba(20, 27, 42, .94)", font=dict(color="#ffffff")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    figure.update_xaxes(showgrid=True, gridcolor="rgba(128,140,170,.16)", zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor="rgba(128,140,170,.16)", zeroline=False)
    return figure


def line_figure(axis, values, labels, selected, title, x_title, y_title, max_points=2400):
    step = _decimate(len(axis), max_points)
    figure = go.Figure()
    for position, label in enumerate(selected):
        index = labels.index(label)
        figure.add_trace(go.Scattergl(
            x=np.asarray(axis)[::step],
            y=np.asarray(values)[::step, index],
            mode="lines",
            name=label,
            line=dict(width=2, color=PALETTE[position % len(PALETTE)]),
            connectgaps=False,
        ))
    figure.update_layout(
        title=title, xaxis_title=x_title, yaxis_title=y_title,
        hovermode="x unified",
    )
    return _style(figure, 440), step


def traces_figure(axis, traces, title, x_title, y_title, max_points=2400):
    step = _decimate(len(axis), max_points)
    figure = go.Figure()
    for position, trace in enumerate(traces):
        figure.add_trace(go.Scattergl(
            x=np.asarray(axis)[::step],
            y=np.asarray(trace["values"])[::step, trace["index"]],
            mode="lines",
            name=trace["name"],
            line=dict(
                dash=trace.get("dash", "solid"),
                width=2,
                color=trace.get("color", PALETTE[position % len(PALETTE)]),
            ),
        ))
    figure.update_layout(
        title=title, xaxis_title=x_title, yaxis_title=y_title,
        hovermode="x unified",
    )
    return _style(figure, 440), step


def plotly(figure):
    st.plotly_chart(
        figure,
        width="stretch",
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "displayModeBar": "hover",
            "toImageButtonOptions": {"format": "png", "filename": "enose_chart", "scale": 2},
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def dataframe(frame, **kwargs):
    st.dataframe(frame, width="stretch", **kwargs)


def array_table(arrays):
    rows = [
        {"array": key, "shape": str(value.shape), "dtype": str(value.dtype)}
        for key, value in arrays.items()
    ]
    return pd.DataFrame(rows)


def download_button(path, label, name):
    payload = data.file_bytes(path)
    st.download_button(label, payload, file_name=name, mime="text/csv")


def download_frame(frame, label, name, key=None):
    st.download_button(
        label,
        frame.to_csv(index=False).encode("utf-8"),
        file_name=name,
        mime="text/csv",
        key=key,
    )


def status_message(status):
    if status == "available":
        st.success("Output tersedia dan file terverifikasi.")
    elif status == "not_applicable":
        st.warning("Tahap ini ditandai Not Applicable pada manifest; tidak ada file output.")
    elif status == "missing":
        st.error("Manifest mencantumkan output, tetapi file tidak ditemukan di disk.")
    else:
        st.info("Tahap ini tidak terdaftar untuk rekaman tersebut.")
