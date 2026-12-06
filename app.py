import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# CoatMatrix ML - Random Forest prediction and optimization
# ---------------------------------------------------------
st.set_page_config(
    page_title="CoatMatrix ML",
    page_icon="🧪",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"

FEATURE_LEVELS = {
    "Current_Density_A_dm2": [2, 3, 4],
    "pH": [3, 4, 5],
    "Temperature_C": [30, 40, 50],
    "Deposition_Time_min": [20, 30, 40],
    "Stirring_Speed_rpm": [200, 300, 400],
    "TiO2_Concentration_g_L": [0.5, 1.0, 1.5],
}

FEATURE_LABELS = {
    "Current_Density_A_dm2": "Current Density (A/dm²)",
    "pH": "pH",
    "Temperature_C": "Temperature (°C)",
    "Deposition_Time_min": "Deposition Time (min)",
    "Stirring_Speed_rpm": "Stirring Speed (rpm)",
    "TiO2_Concentration_g_L": "TiO₂ Concentration (g/L)",
}

TARGET_ALIASES = {
    "hardness": ["microhardness_hv", "microhardness", "hardness_hv", "hardness"],
    "thickness": ["coating_thickness_um", "coating_thickness", "thickness_um", "thickness"],
    "corrosion": ["corrosion_rate_mm_per_year", "corrosion_rate", "corrosion"],
    "wear": ["wear_rate_mm3_per_nm", "wear_rate", "wear"],
}


@st.cache_resource
def load_model():
    saved_model = joblib.load(MODEL_PATH)
    return saved_model


def normalize_name(name):
    return "".join(ch.lower() for ch in str(name) if ch.isalnum())


def find_target_index(targets, aliases):
    normalized_targets = [normalize_name(target) for target in targets]
    normalized_aliases = [normalize_name(alias) for alias in aliases]

    for index, target in enumerate(normalized_targets):
        if target in normalized_aliases:
            return index

    for index, target in enumerate(normalized_targets):
        if any(alias in target or target in alias for alias in normalized_aliases):
            return index

    return None


def make_candidate_table(features):
    """
    Build 27 candidate rows using the same 3-level Taguchi L27 coding
    used for the project's demonstration design:
    A, B, C, A+B, A+2B, A+C (modulo 3).
    """
    if len(features) != 6:
        raise ValueError(
            f"Expected exactly 6 model input features for this L27 design; found {len(features)}."
        )

    for feature in features:
        if feature not in FEATURE_LEVELS:
            raise ValueError(
                f"No optimization levels are configured for model feature: {feature}"
            )

    rows = []
    for a, b, c in itertools.product(range(3), repeat=3):
        codes = [
            a,
            b,
            c,
            (a + b) % 3,
            (a + 2 * b) % 3,
            (a + c) % 3,
        ]
        row = {
            feature: FEATURE_LEVELS[feature][code]
            for feature, code in zip(features, codes)
        }
        rows.append(row)

    return pd.DataFrame(rows, columns=features)


def minmax_score(series, higher_is_better):
    values = pd.to_numeric(series, errors="coerce").astype(float)
    low = values.min()
    high = values.max()

    if pd.isna(low) or pd.isna(high):
        return pd.Series(np.zeros(len(values)), index=values.index)

    if np.isclose(high, low):
        return pd.Series(np.ones(len(values)), index=values.index)

    score = (values - low) / (high - low)
    return score if higher_is_better else 1.0 - score


def thickness_score(values, lower_limit, upper_limit):
    """Score 1 inside the selected target band; decline outside the band."""
    values = pd.to_numeric(values, errors="coerce").astype(float)
    midpoint = (lower_limit + upper_limit) / 2.0
    half_range = max((upper_limit - lower_limit) / 2.0, 1e-12)
    distance = np.where(
        values < lower_limit,
        lower_limit - values,
        np.where(values > upper_limit, values - upper_limit, 0.0)
    )
    # Smoothly reduce the score outside the target band.
    return pd.Series(np.maximum(0.0, 1.0 - distance / max(half_range, midpoint * 0.25, 1e-12)),
                     index=values.index)


st.title("🧪 CoatMatrix ML System")
st.subheader("AI-Assisted Coating Property Prediction & Process Optimization")
st.caption("TiO₂-Reinforced CoFeNi Composite Coatings on CRCA Mild Steel")

if not MODEL_PATH.exists():
    st.error("Trained model not found at models/random_forest_model.pkl. Run train_model.py first.")
    st.stop()

try:
    saved = load_model()
    model = saved["model"]
    features = list(saved["features"])
    targets = list(saved["targets"])
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

st.success("Random Forest model loaded successfully!")

tab_predict, tab_optimize, tab_micro = st.tabs(
    ["🔬 Property Prediction", "⚙️ Process Optimization", "🖼️ Microstructure"]
)

# ---------------------------------------------------------
# Tab 1 - Single-condition prediction
# ---------------------------------------------------------
with tab_predict:
    st.header("1. Experimental Parameters")
    st.caption("Choose one combination to estimate its coating properties.")

    columns = st.columns(3)
    selected_values = {}

    for index, feature in enumerate(features):
        if feature not in FEATURE_LEVELS:
            st.error(f"Missing input levels for {feature}. Check FEATURE_LEVELS in app.py.")
            st.stop()

        with columns[index % 3]:
            selected_values[feature] = st.selectbox(
                FEATURE_LABELS.get(feature, feature),
                FEATURE_LEVELS[feature],
                key=f"predict_{feature}"
            )

    if st.button("Predict Coating Properties", type="primary", key="predict_button"):
        input_data = pd.DataFrame([selected_values], columns=features)
        prediction = model.predict(input_data)[0]

        results = pd.DataFrame({
            "Property": targets,
            "Predicted Value": prediction
        })

        st.header("2. Predicted Coating Properties")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.bar_chart(results.set_index("Property"))


# ---------------------------------------------------------
# Tab 2 - Exhaustive search of the configured 729 candidates
# ---------------------------------------------------------
with tab_optimize:
    st.header("2. Multi-Objective Process Optimization")
    st.write(
        "The app evaluates every combination of the configured three levels "
        "for the six process parameters, then ranks the predicted results."
    )

    st.warning(
        "Research limitation: the current model was trained with synthetic "
        "demonstration records. These rankings are for software testing only. "
        "Do not use them as validated laboratory recommendations."
    )

    target_indices = {
        key: find_target_index(targets, aliases)
        for key, aliases in TARGET_ALIASES.items()
    }

    missing_targets = [key for key, value in target_indices.items() if value is None]

    if missing_targets:
        st.error(
            "The model target names do not clearly identify these required outputs: "
            + ", ".join(missing_targets)
            + ". Check the target names saved in random_forest_model.pkl."
        )
        st.caption(f"Targets found in model: {targets}")
    else:
        st.subheader("Optimization preferences")
        st.write(
            "Hardness is maximized; corrosion and wear rates are minimized. "
            "Thickness is scored against a target range that you choose."
        )

        thickness_values = None
        if st.button("Evaluate and rank the 27 Taguchi L27 runs",
                     type="primary", key="run_optimization"):
            try:
                candidates = make_candidate_table(features)
                all_predictions = model.predict(candidates)

                if len(all_predictions.shape) != 2 or all_predictions.shape[1] != len(targets):
                    st.error("The model prediction output does not match the saved target list.")
                    st.stop()

                st.session_state["coatmatrix_candidates"] = candidates
                st.session_state["coatmatrix_predictions"] = all_predictions
            except Exception as exc:
                st.error(f"Candidate prediction failed: {exc}")

        if "coatmatrix_candidates" in st.session_state and "coatmatrix_predictions" in st.session_state:
            try:
                candidates = st.session_state["coatmatrix_candidates"]
                all_predictions = st.session_state["coatmatrix_predictions"]
                prediction_frame = pd.DataFrame(all_predictions, columns=targets)
                results = pd.concat(
                    [candidates.reset_index(drop=True),
                     prediction_frame.reset_index(drop=True)],
                    axis=1
                )

                hardness_col = targets[target_indices["hardness"]]
                thickness_col = targets[target_indices["thickness"]]
                corrosion_col = targets[target_indices["corrosion"]]
                wear_col = targets[target_indices["wear"]]

                # User-selected target thickness band, initialized from model outputs.
                predicted_thickness = pd.to_numeric(results[thickness_col], errors="coerce")
                observed_min = float(predicted_thickness.min())
                observed_max = float(predicted_thickness.max())

                if np.isclose(observed_min, observed_max):
                    observed_min -= 1.0
                    observed_max += 1.0

                st.markdown("**Set a suitable coating-thickness target range (µm)**")
                low_default = observed_min + (observed_max - observed_min) * 0.25
                high_default = observed_min + (observed_max - observed_min) * 0.75

                lower = st.number_input(
                    "Minimum target thickness (µm)",
                    min_value=float(observed_min - abs(observed_min) - 1),
                    max_value=float(observed_max + abs(observed_max) + 1),
                    value=float(low_default),
                    key="thickness_lower"
                )
                upper = st.number_input(
                    "Maximum target thickness (µm)",
                    min_value=float(observed_min - abs(observed_min) - 1),
                    max_value=float(observed_max + abs(observed_max) + 1),
                    value=float(max(high_default, low_default)),
                    key="thickness_upper"
                )

                st.markdown("**Set objective weights**")
                w1, w2, w3, w4 = st.columns(4)
                with w1:
                    weight_hardness = st.slider("Hardness", 0, 100, 30, key="weight_hardness")
                with w2:
                    weight_thickness = st.slider("Thickness", 0, 100, 20, key="weight_thickness")
                with w3:
                    weight_corrosion = st.slider("Corrosion", 0, 100, 25, key="weight_corrosion")
                with w4:
                    weight_wear = st.slider("Wear", 0, 100, 25, key="weight_wear")

                weights = np.array([
                    weight_hardness, weight_thickness,
                    weight_corrosion, weight_wear
                ], dtype=float)

                if upper <= lower:
                    st.error("Maximum target thickness must be greater than minimum target thickness.")
                elif weights.sum() == 0:
                    st.error("Set at least one objective weight above zero.")
                else:
                    scores = pd.DataFrame(index=results.index)
                    scores["Hardness_Score"] = minmax_score(results[hardness_col], True)
                    scores["Thickness_Score"] = thickness_score(
                        results[thickness_col], lower, upper
                    )
                    scores["Corrosion_Score"] = minmax_score(results[corrosion_col], False)
                    scores["Wear_Score"] = minmax_score(results[wear_col], False)

                    normalized_weights = weights / weights.sum()
                    results["Optimization_Score"] = (
                        scores["Hardness_Score"] * normalized_weights[0]
                        + scores["Thickness_Score"] * normalized_weights[1]
                        + scores["Corrosion_Score"] * normalized_weights[2]
                        + scores["Wear_Score"] * normalized_weights[3]
                    ) * 100.0

                    results = results.sort_values(
                        "Optimization_Score", ascending=False
                    ).reset_index(drop=True)

                    st.success("Candidate evaluation completed: 27 Taguchi L27 runs ranked.")
                    st.metric("Number of Taguchi candidate runs", f"{len(results):,}")

                    st.subheader("Best-ranked candidate (model prediction)")
                    best = results.iloc[0]

                    metric_cols = st.columns(4)
                    metric_cols[0].metric("Predicted hardness", f"{best[hardness_col]:.2f} HV")
                    metric_cols[1].metric("Predicted thickness", f"{best[thickness_col]:.2f} µm")
                    metric_cols[2].metric("Predicted corrosion", f"{best[corrosion_col]:.4f}")
                    metric_cols[3].metric("Predicted wear", f"{best[wear_col]:.6f}")

                    st.write("**Recommended candidate parameters for validation**")
                    best_parameters = pd.DataFrame({
                        "Parameter": [FEATURE_LABELS.get(f, f) for f in features],
                        "Candidate value": [best[f] for f in features]
                    })
                    st.dataframe(best_parameters, use_container_width=True, hide_index=True)

                    st.subheader("Top 10 ranked candidates")
                    st.dataframe(results.head(10), use_container_width=True, hide_index=True)

                    st.subheader("Optimization score comparison")
                    chart_data = results.head(10).copy()
                    chart_data["Candidate"] = [
                        f"Candidate {i + 1}" for i in range(len(chart_data))
                    ]
                    st.bar_chart(chart_data.set_index("Candidate")[["Optimization_Score"]])

                    st.download_button(
                        "Download all 27 Taguchi optimization results (CSV)",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="coatmatrix_L27_optimization_results.csv",
                        mime="text/csv"
                    )

                    st.info(
                        "The score is a user-weighted ranking tool, not a validated "
                        "scientific desirability function. Confirm selected candidates "
                        "with real electrodeposition experiments and characterization."
                    )

            except Exception as exc:
                st.error(f"Optimization could not be completed: {exc}")


# ---------------------------------------------------------
# Tab 3 - SEM image upload
# ---------------------------------------------------------
with tab_micro:
    st.header("3. Microstructure Analysis")
    uploaded_file = st.file_uploader(
        "Upload SEM Microstructure Image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="sem_uploader"
    )

    if uploaded_file:
        st.image(
            uploaded_file,
            caption="Uploaded SEM Microstructure",
            use_container_width=True
        )
        st.info(
            "Image uploaded for visual inspection. Quantitative image analysis "
            "(such as grain size, porosity, or particle distribution) is not "
            "implemented in this version."
        )

st.divider()
st.caption(
    "CoatMatrix ML | Random Forest Regression | Demonstration model – "
    "validate with actual experimental data before research conclusions."
)
