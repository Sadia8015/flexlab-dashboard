from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FLEXLAB XR Cell Digital Twin", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data").exists() else BASE_DIR

FILES = {
    "DER Simulation": "flexlab_der.csv",
    "DS5 Cell A": "ds5-cella-state.csv",
    "DS5 Cell B": "ds5-cellb-state.csv",
    "DS5 External": "ds5-external.csv",
    "DS5 Setpoints": "ds5-setpoints.csv",
}

MISSING_TOKENS = {"None", "none", "NONE", "", "nan", "NaN", "NAN", "null", "NULL"}


@st.cache_data(show_spinner="Loading & cleaning dataset...")
def load_csv(filename: str) -> pd.DataFrame:
  path = DATA_DIR / filename
  if not path.exists():
    return pd.DataFrame()

  df = pd.read_csv(path, low_memory=False)
  df.columns = [str(c).strip() for c in df.columns]

  for col in df.columns:
    if col.lower() in {"date/time", "datetime", "timestamp", "time"}:
      parsed_dt = pd.to_datetime(df[col], errors="coerce")
      if parsed_dt.notna().sum() > len(df) * 0.5:
        df[col] = parsed_dt
      else:
        df[col] = df[col].astype(str).str.strip()
    else:
      if pd.api.types.is_numeric_dtype(df[col]):
        continue
      s = df[col].astype(str).str.strip()
      s = s.where(~s.isin(MISSING_TOKENS), other=None)
      num = pd.to_numeric(s, errors="coerce")
      if num.notna().sum() > 0:
        df[col] = num

  return df


def find_time_col(df: pd.DataFrame) -> str:
  for candidate in df.columns:
    if any(
        k in candidate.lower()
        for k in ["date/time", "datetime", "time", "timestamp"]
    ):
      return candidate
  return df.columns[0]


st.title("FLEXLAB XR Cell Digital Twin Dashboard")
st.caption(
    "FLEXLAB XR Cell (12.8 x 9.1 x 3.7 m) — Zone A & Zone B Digital Twin"
    " (Li & Hong, 2025)"
)

# 1. Data Files Status
st.subheader("Data Files Status")
cols = st.columns(len(FILES))
for col, (label, fname) in zip(cols, FILES.items()):
  p = DATA_DIR / fname
  exists = p.exists()
  size_mb = (p.stat().st_size / (1024 * 1024)) if exists else 0.0
  col.metric(
      label=label,
      value="Ready" if exists else "Missing",
      delta=f"{size_mb:.2f} MB" if exists else None,
  )

st.divider()

# 2. Dataset Explorer & Key Metrics
st.subheader("Dataset Explorer & Key Metrics")
selected_dataset = st.selectbox(
    "Select Dataset",
    options=list(FILES.keys()),
    index=0,
    key="dataset_selector",
)
df = load_csv(FILES[selected_dataset])

if df.empty:
  st.warning(f"Dataset not found or empty: {FILES[selected_dataset]}")
else:
  time_col = find_time_col(df)
  numeric_cols = [
      c
      for c in df.columns
      if c != time_col and pd.api.types.is_numeric_dtype(df[c])
  ]

  k1, k2, k3, k4 = st.columns(4)
  k1.metric("Total Rows", f"{len(df):,}")
  k2.metric("Numeric Signals", f"{len(numeric_cols)}")

  if numeric_cols:
    primary_col = numeric_cols[0]
    s = df[primary_col].dropna()
    k3.metric(
        f"Mean ({primary_col[:22]}...)"
        if len(primary_col) > 22
        else f"Mean ({primary_col})",
        f"{s.mean():.2f}" if not s.empty else "N/A",
    )
    k4.metric(
        f"Max ({primary_col[:22]}...)"
        if len(primary_col) > 22
        else f"Max ({primary_col})",
        f"{s.max():.2f}" if not s.empty else "N/A",
    )
  else:
    k3.metric("Mean", "No numeric data")
    k4.metric("Max", "No numeric data")

  with st.expander("Preview First 20 Rows", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

  if numeric_cols:
    active_cols = [
        c for c in numeric_cols if (df[c].dropna().abs() > 0).sum() > 0
    ]
    default_cols = (
        active_cols[:3]
        if active_cols
        else numeric_cols[: min(3, len(numeric_cols))]
    )

    selected_cols = st.multiselect(
        "Select signals to plot",
        options=numeric_cols,
        default=default_cols,
        key=f"plot_cols_{selected_dataset}",
    )

    if selected_cols:
      fig = go.Figure()
      for c in selected_cols:
        valid = df[[time_col, c]].dropna()
        fig.add_scatter(
            x=valid[time_col],
            y=valid[c],
            mode="lines+markers",
            marker={"size": 4},
            name=c,
        )
      fig.update_layout(
          height=440,
          xaxis_title=time_col,
          yaxis_title="Value",
          template="plotly_dark",
          legend={"orientation": "h", "y": 1.12},
      )
      st.plotly_chart(fig, use_container_width=True)

      st.markdown("#### Selected Signals Summary")
      stats_rows = []
      for c in selected_cols:
        col_series = df[c].dropna()
        stats_rows.append({
            "Signal": c,
            "Valid Points": int(col_series.count()),
            "Mean": (
                round(float(col_series.mean()), 2)
                if not col_series.empty
                else None
            ),
            "Min": (
                round(float(col_series.min()), 2)
                if not col_series.empty
                else None
            ),
            "Max": (
                round(float(col_series.max()), 2)
                if not col_series.empty
                else None
            ),
        })
      st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)
  else:
    st.info("Is dataset mein abhi plot karne ke liye numeric columns nahi mile.")

# 3. Zone A vs Zone B Comparison (DS5 Cell A vs Cell B)
cell_a = load_csv(FILES["DS5 Cell A"])
cell_b = load_csv(FILES["DS5 Cell B"])

if not cell_a.empty and not cell_b.empty:
  st.divider()
  st.subheader("Zone A vs Zone B Comparison (DS5 Cell A vs Cell B)")

  t_a = find_time_col(cell_a)
  t_b = find_time_col(cell_b)

  map_a = {
      c.split("_", 1)[1] if "_" in c else c: c
      for c in cell_a.columns
      if c != t_a and pd.api.types.is_numeric_dtype(cell_a[c])
  }
  map_b = {
      c.split("_", 1)[1] if "_" in c else c: c
      for c in cell_b.columns
      if c != t_b and pd.api.types.is_numeric_dtype(cell_b[c])
  }

  common_metrics = [m for m in map_a if m in map_b]
  if common_metrics:
    metric_choice = st.selectbox(
        "Select common signal to compare Zone A vs Zone B",
        options=common_metrics,
        index=0,
        key="zone_comp_metric",
    )
    col_a = map_a[metric_choice]
    col_b = map_b[metric_choice]

    s_a = cell_a[col_a].dropna()
    s_b = cell_b[col_b].dropna()

    st.caption(
        f"Comparing exact columns: **{col_a}** (Zone A) vs **{col_b}** (Zone"
        " B)"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Zone A Mean", f"{s_a.mean():.2f}" if not s_a.empty else "N/A")
    c2.metric("Zone B Mean", f"{s_b.mean():.2f}" if not s_b.empty else "N/A")
    diff_val = (
        (s_b.mean() - s_a.mean())
        if (not s_a.empty and not s_b.empty)
        else 0.0
    )
    c3.metric("Diff (Zone B - Zone A)", f"{diff_val:+.2f}")
    peak_max = max(
        float(s_a.max()) if not s_a.empty else 0.0,
        float(s_b.max()) if not s_b.empty else 0.0,
    )
    c4.metric("Peak Across Zones", f"{peak_max:.2f}")

    comp_fig = go.Figure()
    valid_a = cell_a[[t_a, col_a]].dropna()
    valid_b = cell_b[[t_b, col_b]].dropna()
    comp_fig.add_scatter(
        x=valid_a[t_a],
        y=valid_a[col_a],
        mode="lines",
        name=f"Zone A ({col_a})",
    )
    comp_fig.add_scatter(
        x=valid_b[t_b],
        y=valid_b[col_b],
        mode="lines",
        name=f"Zone B ({col_b})",
    )
    comp_fig.update_layout(
        height=420,
        xaxis_title="Time",
        yaxis_title=metric_choice,
        template="plotly_dark",
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(comp_fig, use_container_width=True)

# 4. Digital Twin Architecture & Paper Alignment Notes
st.divider()
with st.expander("Digital Twin Architecture & Paper Alignment (Li & Hong, 2025)"):
  st.write(
      "- **Physical Twin Scope:** FLEXLAB XR Cell (12.8 x 9.1 x 3.7 m) with"
      " adjacent **Zone A** and **Zone B** and onsite DER / building sensor"
      " data streams.\n"
      "- **Current Prototype Role:** Web-based visualization & analytics"
      " dashboard exploring DER simulation (flexlab_der.csv), zone operational"
      " states (ds5-cella-state.csv, ds5-cellb-state.csv), external"
      " conditions (ds5-external.csv), and setpoints (ds5-setpoints.csv).\n"
      "- **Full Paper Architecture Reference:** Paper integrates EnergyPlus"
      " models (via FMU), Gymnasium (PyFMI), InfluxDB, and Django/WebSockets"
      " for scenario & KPI analysis (Baseline, DERs, Power Outage)."
  )
