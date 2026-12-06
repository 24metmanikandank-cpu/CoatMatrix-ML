
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="CoatMatrix ML",
    page_icon="🧪",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"

st.title("🧪 CoatMatrix ML System")
st.subheader("AI-Assisted Coating Property Prediction")
st.caption("TiO₂-Reinforced CoFeNi Composite Coatings on CRCA Mild Steel")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

saved = load_model()
model = saved["model"]
features = saved["features"]
targets = saved["targets"]

st.success("Random Forest model loaded successfully!")

st.header("1. Experimental Parameters")

col1, col2, col3 = st.columns(3)

with col1:
    current = st.selectbox("Current Density (A/dm²)", [2, 3, 4])
    ph = st.selectbox("pH", [3, 4, 5])

with col2:
    temperature = st.selectbox("Temperature (°C)", [30, 40, 50])
    time = st.selectbox("Deposition Time (min)", [20, 30, 40])

with col3:
    stirring = st.selectbox("Stirring Speed (rpm)", [200, 300, 400])
    tio2 = st.selectbox("TiO₂ Concentration (g/L)", [0.5, 1.0, 1.5])

if st.button("Predict Coating Properties", type="primary"):
    input_data = pd.DataFrame([{
        "Current_Density_A_dm2": current,
        "pH": ph,
        "Temperature_C": temperature,
        "Deposition_Time_min": time,
        "Stirring_Speed_rpm": stirring,
        "TiO2_Concentration_g_L": tio2
    }], columns=features)

    predictions = model.predict(input_data)[0]

    st.header("2. Predicted Coating Properties")

    results = pd.DataFrame({
        "Property": targets,
        "Predicted Value": predictions
    })

    st.dataframe(results, use_container_width=True)

    st.bar_chart(
        results.set_index("Property")
    )

st.divider()

st.header("3. Microstructure Analysis")
uploaded_file = st.file_uploader(
    "Upload SEM Microstructure Image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

if uploaded_file:
    st.image(
        uploaded_file,
        caption="Uploaded SEM Microstructure",
        use_container_width=True
    )
    st.info(
        "Image uploaded for visual inspection. "
        "Quantitative microstructure analysis is not implemented yet."
    )

st.caption(
    "CoatMatrix ML | Random Forest Regression | "
    "Demonstration model – validate with experimental data."
)
