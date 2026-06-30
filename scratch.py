import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score

DATA_FILE = "data/dataset.csv"
RL_FILE = "data/rl_attack_samples.csv"
FEATURES = ["temperature", "humidity", "movement", "sound_level", "battery", "fuzz", "interval"]

df = pd.read_csv(DATA_FILE)
rl_df = pd.read_csv(RL_FILE)

normal_data = df[df["label"] == 0][FEATURES].values
rl_data = rl_df[FEATURES].values

iso_model = joblib.load("models/isolation_forest.pkl")
iso_scaler = joblib.load("models/scaler.pkl")

# Test on RL samples
iso_in = iso_scaler.transform(rl_data)
iso_preds = iso_model.predict(iso_in)
rl_detected = np.mean(iso_preds == -1) * 100
rl_evaded = 100 - rl_detected

print(f"Isolation Forest vs RL Attack:")
print(f"  Detected : {rl_detected:.1f}%")
print(f"  Evaded   : {rl_evaded:.1f}%")

