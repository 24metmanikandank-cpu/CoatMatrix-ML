
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

# Illustrative levels for software testing only
levels = [
    [2, 3, 4],          # Current density (A/dm2)
    [3, 4, 5],          # pH
    [30, 40, 50],       # Temperature (C)
    [20, 30, 40],       # Deposition time (min)
    [200, 300, 400],    # Stirring speed (rpm)
    [0.5, 1.0, 1.5]     # TiO2 concentration (g/L)
]

rows = []

# Generate 27 Taguchi-style combinations
for a in range(3):
    for b in range(3):
        for c in range(3):

            codes = [
                a,
                b,
                c,
                (a + b) % 3,
                (a + 2*b) % 3,
                (a + c) % 3
            ]

            current, ph, temp, time, speed, tio2 = [
                levels[i][codes[i]] for i in range(6)
            ]

            # Artificial outputs for testing the application only
            hardness = (
                250 + 12*current - 5*abs(ph-4)
                + 0.8*temp + 0.5*tio2*10
                + rng.normal(0, 5)
            )

            thickness = (
                5 + 0.35*time + 0.015*current*10
                + rng.normal(0, 1)
            )

            corrosion = (
                0.8 - 0.08*tio2 - 0.03*current
                + 0.02*abs(ph-4)
                + rng.normal(0, 0.03)
            )

            wear = (
                0.0008 - 0.00008*tio2
                - 0.00002*current
                + rng.normal(0, 0.00002)
            )

            rows.append({
                "Current_Density_A_dm2": current,
                "pH": ph,
                "Temperature_C": temp,
                "Deposition_Time_min": time,
                "Stirring_Speed_rpm": speed,
                "TiO2_Concentration_g_L": tio2,
                "Microhardness_HV": max(hardness, 1),
                "Coating_Thickness_um": max(thickness, 0.1),
                "Corrosion_Rate_mm_per_year": max(corrosion, 0.01),
                "Wear_Rate_mm3_per_Nm": max(wear, 0.00001)
            })

df = pd.DataFrame(rows)

output_path = DATASET_DIR / "coating_data_demo.csv"
df.to_csv(output_path, index=False)

print("Successfully generated demo dataset!")
print("Number of records:", len(df))
print("Saved at:", output_path)
print(df.head())
