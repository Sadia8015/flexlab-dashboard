from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FLEXLAB XR Cell Digital Twin", layout="wide")

DATA_DIR = Path(__file__).resolve().parent / "data"

FILES = {
    "DER Simulation": "flexlab_der.csv",
    "DS5 Cell A": "ds5-cella-state.csv",
    "DS5 Cell B": "ds5-cellb-state.csv",
    "DS5 External": "ds5-external.csv",
    "DS5 Setpoints": "ds5-setpoints.csv",
}

@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / filename)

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
        c for c in der.columns
        if c != time_col and pd.api.types.is_numeric_dtype(der[c])
    ]
    if numeric_cols:
        st.subheader("DER Time Series Explorer")
        selected = st.multiselect(
            "Select columns",
            options=numeric_cols,
            default=numeric_cols[: min(3, len(numeric_cols))],
        )
        if selected:
            fig = go.Figure()
            for c in selected:
                fig.add_scatter(x=der[time_col], y=der[c], mode="lines", name=c)
            fig.update_layout(height=420, xaxis_title=time_col)
            st.plotly_chart(fig, use_container_width=True)
else:
    st.warning(f"Missing file: {der_path}")
