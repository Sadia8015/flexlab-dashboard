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


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
  path = DATA_DIR / filename
  if not path.exists():
    return pd.DataFrame()
  df = pd.read_csv(path)
  df.columns = [str(c).strip() for c in df.columns]

  for col in df.columns:
    if col.lower() not in {"date/time", "datetime", "timestamp", "time"}:
      cleaned = (
          df[col]
          .astype(str)
          .str.strip()
          .replace({
              "None": None,
              "none": None,
              "": None,
              "nan": None,
              "NaN": None,
          })
      )
      num = pd.to_numeric(cleaned, errors="coerce")
      if num.notna().sum() > 0:
        df[col] = num

  return df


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

# 2. Dataset Selector & KPI Summary
st.subheader("Dataset Explorer & Key Metrics")
selected_dataset = st.selectbox("Select Dataset", options=list(FILES.keys()))
df = load_csv(FILES[selected_dataset])

if df.empty:
  st.warning(f"Dataset not found or empty: {FILES[selected_dataset]}")
else:
  time_col = None
  for candidate in df.columns:
    if any(
        k in candidate.lower()
        for k in ["date/time", "datetime", "time", "timestamp"]
    ):
      time_col = candidate
      break
  if time_col is None:
    time_col = df.columns[0]

  numeric_cols = [
      c
      for c in df.columns
      if c != time_col and pd.api.types.is_numeric_dtype(df[c])
  ]

  # Top KPI row based on active numeric columns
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

  # Preview table
  with st.expander("Preview First 20 Rows", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

  # Time Series Plot
  if numeric_cols:
    active_cols = [c for c in numeric_cols if (df[c].dropna().abs() > 0).sum() > 0]
    default_cols = (
        active_cols[:3]
        if active_cols
        else numeric_cols[: min(3, len(numeric_cols))]
    )

    selected_cols = st.multiselect(
        "Select signals to plot",
        options=numeric_cols,
        default=default_cols,
    )

    if selected_cols:
      fig = go.Figure()
      for c in selected_cols:
        valid = df[[time_col, c]].dropna()
        fig.add_scatter(
            x=valid[time_col].astype(str).str.strip(),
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
  else:
    st.info(
        "Is dataset mein abhi plot karne ke liye numeric columns nahi mile."
    )
