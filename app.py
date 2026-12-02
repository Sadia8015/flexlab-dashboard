from pathlib import Path
import numpy as np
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

MISSING_TOKENS = {"none", "nan", "null", ""}


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
  path = DATA_DIR / filename
  if not path.exists():
    return pd.DataFrame()

  df = pd.read_csv(path, low_memory=False)
  df.columns = [str(c).strip() for c in df.columns]

  for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
      continue
    s = df[col].astype(str).str.strip()
    s = s.where(~s.str.lower().isin(MISSING_TOKENS), other=np.nan)

    if any(
        k in col.lower() for k in ["date/time", "datetime", "time", "timestamp"]
    ):
      dt = pd.to_datetime(s, errors="coerce")
      df[col] = dt if dt.notna().sum() > len(df) * 0.5 else s
    else:
      num = pd.to_numeric(s, errors="coerce")
      if num.notna().sum() > 0:
        df[col] = num
      else:
        df[col] = s

  return df


@st.cache_data(show_spinner=False)
def inspect_dataset(filename: str):
  df = load_csv(filename)
  if df.empty:
    return df, None, [], {}

  time_col = None
  for c in df.columns:
    if any(
        k in c.lower() for k in ["date/time", "datetime", "time", "timestamp"]
    ):
      time_col = c
      break
  if time_col is None:
    time_col = df.columns[0]

  numeric_cols = [
      c for c in df.columns if c != time_col and pd.api.types.is_numeric_dtype(df[c])
  ]

  stats = {}
  for c in numeric_cols:
    non_null = df[c].dropna()
    stats[c] = {
        "mean": float(non_null.mean()) if not non_null.empty else None,
        "max": float(non_null.max()) if not non_null.empty else None,
        "min": float(non_null.min()) if not non_null.empty else None,
    }

  return df, time_col, numeric_cols, stats


st.title("FLEXLAB XR Cell Digital Twin Dashboard")
st.caption("FLEXLAB XR Cell (12.8 x 9.1 x 3.7 m) — Zone A & Zone B Digital Twin")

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


@st.fragment
def dataset_explorer_fragment():
  st.subheader("Dataset Explorer & Key Metrics")
  selected_dataset = st.selectbox(
      "Select Dataset",
      options=list(FILES.keys()),
      key="dataset_selectbox_main",
  )

  fname = FILES[selected_dataset]
  df, time_col, numeric_cols, stats = inspect_dataset(fname)

  if df.empty:
    st.warning(f"Missing file: {fname}")
    return

  st.caption(
      f"Active file: `{fname}` | Columns: **{len(df.columns)}** | Time axis:"
      f" `{time_col}`"
  )
  with st.expander("View Actual Column Names", expanded=False):
    st.code(", ".join(df.columns.tolist()), language=None)

  k1, k2, k3, k4 = st.columns(4)
  k1.metric("Total Rows", f"{len(df):,}")
  k2.metric("Numeric Signals", f"{len(numeric_cols)}")

  if numeric_cols:
    primary_col = numeric_cols[0]
    p_mean = stats[primary_col]["mean"]
    p_max = stats[primary_col]["max"]
    short_name = (
        f"{primary_col[:22]}..." if len(primary_col) > 22 else primary_col
    )
    k3.metric(
        f"Mean ({short_name})", f"{p_mean:.2f}" if p_mean is not None else "N/A"
    )
    k4.metric(
        f"Max ({short_name})", f"{p_max:.2f}" if p_max is not None else "N/A"
    )
  else:
    k3.metric("Mean", "No numeric data")
    k4.metric("Max", "No numeric data")

  with st.expander("Preview First 20 Rows", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

  if not numeric_cols:
    st.info("No numeric columns available to plot in this dataset.")
    return

  default_cols = numeric_cols[: min(3, len(numeric_cols))]
  selected_cols = st.multiselect(
      "Select signals to plot",
      options=numeric_cols,
      default=default_cols,
      key=f"signals_multiselect_{selected_dataset}",
  )

  if not selected_cols:
    st.info("Kam se kam ek signal select karein graph dekhne ke liye.")
    return

  # Smart step taake browser hamesha fast aur smooth rahe
  stride = max(1, len(df) // 2500)
  plot_df = df.iloc[::stride] if stride > 1 else df
  x_axis = plot_df[time_col]

  fig = go.Figure()
  for c in selected_cols:
    y_series = plot_df[c]
    mask = y_series.notna()
    fig.add_scatter(
        x=x_axis[mask],
        y=y_series[mask],
        mode="lines",
        name=c,
    )

  fig.update_layout(
      height=440,
      xaxis_title=time_col,
      yaxis_title="Value",
      template="plotly_dark",
      hovermode="x unified",
      legend={"orientation": "h", "y": 1.12},
  )

  if stride > 1:
    st.caption(
        f"Showing every {stride}th point ({len(plot_df):,} of {len(df):,}"
        " rows) for smooth & fast rendering."
    )

  st.plotly_chart(fig, use_container_width=True)


dataset_explorer_fragment()
