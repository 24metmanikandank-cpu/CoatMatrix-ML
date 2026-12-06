
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------------
# COATMATRIX ML - RANDOM FOREST MODEL
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "coating_data_demo.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"

# Six input parameters
FEATURES = [
    "Current_Density_A_dm2",
    "pH",
    "Temperature_C",
    "Deposition_Time_min",
    "Stirring_Speed_rpm",
    "TiO2_Concentration_g_L"
]

# Four predicted properties
TARGETS = [
    "Microhardness_HV",
    "Coating_Thickness_um",
    "Corrosion_Rate_mm_per_year",
    "Wear_Rate_mm3_per_Nm"
]


def train_model():

    print("\n===================================")
    print("      COATMATRIX ML SYSTEM")
    print("      RANDOM FOREST REGRESSION")
    print("===================================\n")

    # Check dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    # Check column names
    required_columns = FEATURES + TARGETS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    # Convert required values to numeric
    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Remove incomplete experimental records
    df = df.dropna(subset=required_columns)

    print("Valid experimental records:", len(df))

    # Require enough records for a basic train/test split
    if len(df) < 10:
        raise ValueError(
            "At least 10 complete experimental records "
            "are required for this initial training setup. "
            "Collect more real measurements first."
        )

    X = df[FEATURES]
    y = df[TARGETS]

    # Split experimental data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Random Forest model
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    # Train model
    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    print("\nMODEL PERFORMANCE")
    print("-----------------------------------")

    for i, target in enumerate(TARGETS):

        actual = y_test.iloc[:, i]
        predicted = predictions[:, i]

        mae = mean_absolute_error(
            actual, predicted
        )

        print(f"\nProperty: {target}")
        print(f"MAE: {mae:.4f}")

        if len(actual) >= 2:
            r2 = r2_score(actual, predicted)
            print(f"R2 Score: {r2:.4f}")

    # Save trained model and metadata
    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "targets": TARGETS
        },
        MODEL_PATH
    )

    print("\n===================================")
    print("MODEL TRAINING COMPLETED")
    print("Model saved successfully!")
    print("Location:", MODEL_PATH)
    print("===================================")


if __name__ == "__main__":
    train_model()
