# app.py
import streamlit as st
import os
from src.predict_utils import load_model, prepare_input

st.set_page_config(page_title="Player Rating - Turf Theme", layout="centered")

# ----- Turf styles -----
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #0b3d0b 0%, #06320a 100%); color: #e9f7ea; }
    .header { background: rgba(255,255,255,0.03); border-radius: 10px; padding: 10px 16px; margin-bottom: 12px; }
    .card { background: rgba(0,0,0,0.25); border-radius: 10px; padding: 14px; box-shadow: 0 6px 18px rgba(0,0,0,0.4); }
    .btn { background: linear-gradient(90deg,#38b000,#2c8e00); color: white; border-radius:8px; padding:8px 16px;}
    h1 { color: #dff7d6; margin: 4px 0; }
    .muted { color: #b9e6b9; font-size:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----- Header (uses your local image file) -----
HEADER_IMAGE = "/mnt/data/0968153a-87c4-490b-b64c-b80c57fe6632.png"

with st.container():
    st.markdown("<div class='header'>", unsafe_allow_html=True)
    cols = st.columns([1, 3])
    with cols[0]:
        if os.path.exists(HEADER_IMAGE):
            st.image(HEADER_IMAGE, width=120)
    with cols[1]:
        st.markdown("<h1>Player Rating Predictor</h1>", unsafe_allow_html=True)
        st.markdown("<div class='muted'>Turf theme • Simple inputs • Robust predictions</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ----- Load model helper -----
try:
    model = load_model()
except Exception as e:
    st.error(f"Model load error: {e}")
    st.stop()

# ----- Inputs (minimal) -----
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("Enter player stats")

c1, c2, c3 = st.columns(3)
with c1:
    age = st.number_input("Age", 16, 50, 24)
    height = st.number_input("Height (cm)", 150, 210, 178)
    weight = st.number_input("Weight (kg)", 50, 120, 75)

with c2:
    pace = st.number_input("Pace", 1, 99, 72)
    shooting = st.number_input("Shooting", 1, 99, 70)
    passing = st.number_input("Passing", 1, 99, 72)

with c3:
    dribbling = st.number_input("Dribbling", 1, 99, 74)
    defending = st.number_input("Defending", 1, 99, 45)
    potential = st.number_input("Potential", 1, 99, 77)

predict = st.button("Predict Rating")
st.markdown("</div>", unsafe_allow_html=True)

# ----- Predict action -----
if predict:
    sample = {
        "age": age,
        "height_cm": height,
        "weight_kg": weight,
        "pace": pace,
        "shooting": shooting,
        "passing": passing,
        "dribbling": dribbling,
        "defending": defending,
        "potential": potential,
    }

    try:
        X = prepare_input(sample)   # returns single-row DataFrame aligned with training features
    except Exception as e:
        st.error(f"Failed to prepare input: {e}")
        st.stop()

    # show a simple table preview (no transpose — avoids Arrow errors)
    st.markdown("### Input preview")
    st.dataframe(X.head(1))  # safe: avoids transposed mixed-type columns

    # prediction
    try:
        pred = model.predict(X)[0]
        st.markdown("### Predicted Overall Rating")
        st.markdown(f"## 🌟 {pred:.2f}")
    except Exception as e:
        st.error(f"Prediction error: {e}")

# ----- Footer -----
st.write("---")
st.write("Built with Streamlit • Turf theme")
