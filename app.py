from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="FLEXLAB XR Cell Digital Twin", page_icon="🏢", layout="wide"
)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data").exists() else BASE_DIR

FILES = {
    "DER Simulation": "flexlab_der.csv",
    "DS5 Cell A": "ds5-cella-state.csv",
    "DS5 Cell B": "ds5-cellb-state.csv",
    "DS5 External": "ds5-external.csv",
    "DS5 Setpoints": "ds5-setpoints.csv",
}

NA_VALUES = ["none", "None", "NONE", "nan", "NaN", "null", "NULL", "", " "]
TIME_HINTS = ("date/time", "datetime", "timestamp", "date", "time")
MAX_POINTS = 2000  # max points drawn per signal (keeps the browser fast)
COLORS = qualitative.Plotly

RESAMPLE_OPTIONS = {
    "Raw (no averaging)": None,
    "1 minute": "1min",
    "5 minutes": "5min",
    "15 minutes": "15min",
    "1 hour": "1h",
    "1 day": "1D",
}


def _stretch() -> dict:
    """Streamlit >= 1.50 uses width='stretch'; older versions use
    use_container_width=True."""
    try:
        ver = tuple(int(p) for p in st.__version__.split(".")[:2])
    except ValueError:
        ver = (0, 0)
    return {"width": "stretch"} if ver >= (1, 50) else {"use_container_width": True}


STRETCH = _stretch()


# --------------------------------------------------------------------------
# Data loading (cached; re-reads automatically if the file changes)
# --------------------------------------------------------------------------
def find_time_col(columns) -> str | None:
    lowered = {c: c.lower() for c in columns}
    for hint in TIME_HINTS:  # earlier hints have higher priority
        for c, low in lowered.items():
            if hint in low:
                return c
    return None


@st.cache_data(show_spinner="Loading data...")
def load_csv(filename: str, mtime: float):
    """Returns (df, time_col, numeric_cols). `mtime` only invalidates cache."""
    path = DATA_DIR / filename
    df = pd.read_csv(path, low_memory=False, na_values=NA_VALUES)
    df.columns = [str(c).strip() for c in df.columns]

    # Time column: parse once, sort, drop unparseable rows
    time_col = find_time_col(df.columns)
    if time_col is not None:
        parsed = pd.to_datetime(df[time_col], errors="coerce")
        if parsed.notna().mean() > 0.5:
            df[time_col] = parsed
            df = df.dropna(subset=[time_col]).sort_values(time_col)
            df = df.reset_index(drop=True)
        else:
            time_col = None

    # Convert text columns that are really numbers
    for col in df.columns:
        if col == time_col or df[col].dtype != object:
            continue
        converted = pd.to_numeric(df[col].str.strip(), errors="coerce")
        n_valid = converted.notna().sum()
        if n_valid > 0 and n_valid >= 0.5 * df[col].notna().sum():
            df[col] = converted

    # Smaller memory footprint = faster everything
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype("float32")

    numeric_cols = [
        c
        for c in df.select_dtypes("number").columns
        if c != time_col and df[c].notna().any()
    ]
    return df, time_col, tuple(numeric_cols)


def file_info(filename: str):
    path = DATA_DIR / filename
    if not path.exists():
        return None
    return path.stat().st_size / (1024 * 1024), path.stat().st_mtime


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------
def minmax_downsample(x: np.ndarray, y: np.ndarray, max_points: int):
    """Keep the min and max of every bucket so peaks/dips are never lost."""
    n = len(y)
    if n <= max_points:
        return x, y
    edges = np.linspace(0, n, max_points // 2 + 1, dtype=int)
    keep = []
    for s, e in zip(edges[:-1], edges[1:]):
        if e <= s:
            continue
        seg = y[s:e]
        keep.extend({s + int(np.argmin(seg)), s + int(np.argmax(seg))})
    idx = np.unique(keep)
    return x[idx], y[idx]


def prepare_plot_data(df, time_col, cols, date_range, rule, agg):
    data = df[([time_col] if time_col else []) + cols]
    if time_col and date_range:
        data = data[data[time_col].between(*date_range)]
    if time_col:
        data = data.set_index(time_col)
        if rule:
            data = data.resample(rule).agg(agg)
    return data


def build_figure(data, cols, layout_mode, normalize, time_label):
    stacked = layout_mode == "Separate panels" and len(cols) > 1
    n = len(cols)
    if stacked:
        fig = make_subplots(
            rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.03
        )
    else:
        fig = go.Figure()

    x_full = data.index.to_numpy()
    for i, c in enumerate(cols):
        y = data[c].to_numpy(dtype="float64")
        mask = ~np.isnan(y)
        x, y = x_full[mask], y[mask]
        if normalize and not stacked and len(y):
            span = y.max() - y.min()
            y = (y - y.min()) / span if span else np.zeros_like(y)
        x, y = minmax_downsample(x, y, MAX_POINTS)
        trace = go.Scattergl(
            x=x,
            y=y,
            mode="lines",
            name=c,
            line={"width": 1.6, "color": COLORS[i % len(COLORS)]},
            hovertemplate=f"<b>{c}</b><br>%{{x}}<br>%{{y:.3f}}<extra></extra>",
        )
        if stacked:
            fig.add_trace(trace, row=i + 1, col=1)
            fig.update_yaxes(
                title_text=c[:24], title_font={"size": 10}, row=i + 1, col=1
            )
        else:
            fig.add_trace(trace)

    fig.update_layout(
        template="plotly_dark",
        height=max(420, 230 * n) if stacked else 480,
        hovermode="x unified",
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={"orientation": "h", "y": 1.08, "x": 0},
        showlegend=not stacked,
        dragmode="zoom",
    )
    if not stacked:
        fig.update_yaxes(
            title_text="Normalized (0–1)" if normalize else "Value"
        )
        fig.update_xaxes(title_text=time_label)
    else:
        fig.update_xaxes(title_text=time_label, row=n, col=1)
    return fig


# --------------------------------------------------------------------------
# Page header + file status
# --------------------------------------------------------------------------
st.title("🏢 FLEXLAB XR Cell Digital Twin")
st.caption("FLEXLAB XR Cell (12.8 × 9.1 × 3.7 m) — Zone A & Zone B")

status_cols = st.columns(len(FILES))
for col, (label, fname) in zip(status_cols, FILES.items()):
    info = file_info(fname)
    col.metric(
        label,
        "✅ Ready" if info else "❌ Missing",
        f"{info[0]:.2f} MB" if info else None,
        delta_color="off",
    )

st.divider()


# --------------------------------------------------------------------------
# Explorer (a fragment: changing a widget re-runs only this block)
# --------------------------------------------------------------------------
@st.fragment
def explorer():
    st.subheader("Dataset Explorer")

    selected = st.selectbox("Dataset", list(FILES), key="dataset")
    fname = FILES[selected]
    info = file_info(fname)
    if info is None:
        st.warning(f"File not found: `{fname}`. Upload it next to app.py.")
        return

    df, time_col, numeric_cols = load_csv(fname, info[1])
    if df.empty:
        st.warning(f"`{fname}` is empty.")
        return

    # ---- Key metrics ----
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Columns", f"{len(df.columns)}  ({len(numeric_cols)} numeric)")
    if time_col:
        span = f"{df[time_col].min():%Y-%m-%d} → {df[time_col].max():%Y-%m-%d}"
        step = df[time_col].diff().median()
        m3.metric("Time range", span)
        m4.metric("Sampling interval", str(step).replace("0 days ", ""))
    else:
        m3.metric("Time range", "No time column")
        m4.metric("Sampling interval", "—")

    if not numeric_cols:
        st.info("This dataset has no numeric columns to plot.")
        st.dataframe(df.head(50), **STRETCH)
        return

    tab_chart, tab_stats, tab_data, tab_cols = st.tabs(
        ["📈 Chart", "📊 Statistics", "🗂 Data table", "ℹ️ Columns"]
    )

    # ---- Chart tab ----
    with tab_chart:
        chosen = st.multiselect(
            "Signals to plot (type to search)",
            numeric_cols,
            default=list(numeric_cols[:3]),
            key=f"signals_{selected}",
        )

        c1, c2, c3 = st.columns(3)
        layout_mode = c1.radio(
            "Layout",
            ["Separate panels", "Single chart"],
            horizontal=True,
            key=f"layout_{selected}",
            help="Separate panels = one clear graph per signal "
            "(best when units differ).",
        )
        normalize = c2.toggle(
            "Normalize (0–1)",
            value=False,
            key=f"norm_{selected}",
            help="Compare shapes of signals with different units "
            "(Single chart only).",
        )
        rule_label = "Raw (no averaging)"
        agg_name = "mean"
        if time_col:
            rule_label = c3.selectbox(
                "Average over",
                list(RESAMPLE_OPTIONS),
                key=f"rule_{selected}",
                help="Smooths noisy data and speeds up large files.",
            )
            if RESAMPLE_OPTIONS[rule_label]:
                agg_name = c3.selectbox(
                    "Method", ["mean", "min", "max"], key=f"agg_{selected}"
                )

        date_range = None
        if time_col:
            # NOTE: st.slider with datetimes crashes for dates the browser
            # cannot represent exactly (e.g. year < 1684). A select_slider
            # over row positions works for any date.
            times = df[time_col]
            if len(times) > 1 and times.iloc[0] < times.iloc[-1]:
                pos = np.unique(
                    np.linspace(0, len(times) - 1, min(len(times), 300)).astype(int)
                )
                a, b = st.select_slider(
                    "Time window",
                    options=list(range(len(pos))),
                    value=(0, len(pos) - 1),
                    format_func=lambda i: f"{times.iloc[pos[i]]:%Y-%m-%d %H:%M}",
                    key=f"window_{selected}",
                )
                date_range = (times.iloc[pos[a]], times.iloc[pos[b]])

        if not chosen:
            st.info("Select at least one signal to see the graph.")
        else:
            if layout_mode == "Separate panels" and len(chosen) > 8:
                st.warning("Showing the first 8 signals in separate panels.")
                chosen = chosen[:8]
            data = prepare_plot_data(
                df,
                time_col,
                chosen,
                date_range,
                RESAMPLE_OPTIONS[rule_label],
                {c: agg_name for c in chosen},
            )
            if data.dropna(how="all").empty:
                st.info("No data in the selected time window.")
            else:
                fig = build_figure(
                    data, chosen, layout_mode, normalize, time_col or "Row"
                )
                st.plotly_chart(
                    fig,
                    config={
                        "displaylogo": False,
                        "scrollZoom": True,
                        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    },
                    **STRETCH,
                )
                st.caption(
                    f"{len(data):,} rows in view • each line is drawn with at most "
                    f"{MAX_POINTS:,} points (peaks preserved). Drag to zoom, "
                    "double-click to reset."
                )
                st.download_button(
                    "⬇️ Download this view (CSV)",
                    data.to_csv().encode("utf-8"),
                    file_name=f"{Path(fname).stem}_view.csv",
                    mime="text/csv",
                    key=f"dl_{selected}",
                )

    # ---- Statistics tab ----
    with tab_stats:
        stats = df[list(numeric_cols)].describe().T
        stats["missing %"] = (1 - stats["count"] / len(df)) * 100
        stats = stats[["mean", "std", "min", "50%", "max", "missing %"]]
        stats = stats.rename(columns={"50%": "median"})
        st.dataframe(stats.round(3), **STRETCH)

    # ---- Data table tab ----
    with tab_data:
        n_rows = st.slider(
            "Rows to preview", 10, 500, 50, step=10, key=f"rows_{selected}"
        )
        st.dataframe(df.head(n_rows), **STRETCH)

    # ---- Columns tab ----
    with tab_cols:
        overview = pd.DataFrame(
            {
                "column": df.columns,
                "type": [str(t) for t in df.dtypes],
                "missing %": (df.isna().mean() * 100).round(2).to_numpy(),
            }
        )
        st.dataframe(overview, hide_index=True, **STRETCH)


explorer()
