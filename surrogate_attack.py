import requests
import time
import random
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Target Server
SERVER_URL = "http://127.0.0.1:8080/data"

# Load local surrogate models
try:
    model = joblib.load("models/isolation_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
except:
    print("[-] Error loading models! Make sure they exist in models/ directory.")
    exit(1)

print("\n[*] Starting Surrogate Model Optimization Attack (iotids2 style)")
print("[*] Generating candidates locally to find the 'most normal' looking attack...\n")

success = 0
total = 0

def simulate_features(fuzz, interval):
    # Simulate a realistic baseline with the injected fuzz
    return [
        33.0 + random.uniform(-0.1, 0.1),  # temperature
        65.0 + random.uniform(-0.5, 0.5),  # humidity
        0,                                 # movement
        40.0 + random.uniform(-2, 2),      # sound_level
        80.0,                              # battery
        fuzz,                              # fuzz (ATTACK INJECTION)
        interval                           # interval
    ]

for i in range(50):
    candidates = []

    # 1. Generate random attack candidates
    for _ in range(20):
        test_fuzz = random.randint(1, 10)
        test_interval = random.randint(400, 1200)

        features = simulate_features(test_fuzz, test_interval)
        
        # 2. Evaluate against local surrogate model
        X = scaler.transform([features])
        score = model.decision_function(X)[0]  
        
        # We want the highest score (most normal-looking to the Isolation Forest)
        candidates.append((test_fuzz, test_interval, score, features))

    # 3. Pick the absolute best attack vector
    best_fuzz, best_interval, best_score, best_features = max(candidates, key=lambda x: x[2])

    # 4. Fire the "optimal" attack packet to the server
    payload = {
        "temperature": best_features[0],
        "humidity":    best_features[1],
        "movement":    best_features[2],
        "sound_level": best_features[3],
        "battery":     best_features[4],
        "fuzz":        best_fuzz,
        "interval":    best_interval
    }

    try:
        response = requests.post(SERVER_URL, json=payload, timeout=2)
        result = response.json()
        detected = result.get("detected", 1)
    except:
        detected = 1

    total += 1
    if detected == 0:
        success += 1
        status = "✅ EVADED"
    else:
        status = "🚨 CAUGHT"

    print(f"[{i:02d}] {status} | Fuzz={best_fuzz:2d}, Interval={best_interval:4d} | Surrogate Score: {best_score:7.4f}")
    time.sleep(1)

print("\n=== RESULT ===")
print(f"Attack Success Rate: {success/total*100:.2f}%")
