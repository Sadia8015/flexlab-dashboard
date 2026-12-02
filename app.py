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
  df = pd.read_csv(DATA_DIR / filename)
  df.columns = [str(c).strip() for c in df.columns]

  for col in df.columns:
    if col != "Date/Time":
      cleaned = (
          df[col]
          .astype(str)
          .str.strip()
          .replace({"None": None, "none": None, "": None, "nan": None})
      )
      num = pd.to_numeric(cleaned, errors="coerce")
      if num.notna().sum() > 0:
        df[col] = num

  return df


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

der_path = DATA_DIR / FILES["DER Simulation"]
if der_path.exists():
  der = load_csv(FILES["DER Simulation"])
  st.subheader("DER Simulation Preview")
  st.write(f"Rows: `{len(der)}` | Columns: `{der.shape[1]}`")
  st.dataframe(der.head(20), use_container_width=True)

  time_col = "Date/Time" if "Date/Time" in der.columns else der.columns[0]
  numeric_cols = [
      c
      for c in der.columns
      if c != time_col and pd.api.types.is_numeric_dtype(der[c])
  ]
  if numeric_cols:
    st.subheader("DER Time Series Explorer")

    active_cols = [
        c for c in numeric_cols if (der[c].dropna().abs() > 0).sum() > 0
    ]
    default_cols = (
        active_cols[:3]
        if active_cols
        else numeric_cols[: min(3, len(numeric_cols))]
    )

    selected = st.multiselect(
        "Select columns",
        options=numeric_cols,
        default=default_cols,
    )
    if selected:
      fig = go.Figure()
      for c in selected:
        valid = der[[time_col, c]].dropna()
        fig.add_scatter(
            x=valid[time_col].astype(str).str.strip(),
            y=valid[c],
            mode="lines+markers",
            marker={"size": 4},
            name=c,
        )
      fig.update_layout(
          height=420,
          xaxis_title=time_col,
          yaxis_title="Value",
          template="plotly_dark",
      )
      st.plotly_chart(fig, use_container_width=True)
else:
  st.warning(f"Missing file: {der_path}")
