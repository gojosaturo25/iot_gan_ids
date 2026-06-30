"""
Enhanced Data Collection Server with Live IDS
===============================================
Phase 7: Modified version of collect_data.py that:
  1. Accepts sensor data via POST /data (same as original)
  2. Runs the ensemble IDS (Autoencoder + Isolation Forest) 
     on EVERY incoming packet in real-time
  3. Returns detection result to the ESP32 attacker
  4. Logs all results to data/ota_attack_log.csv
  5. Provides /results endpoint with live statistics

Run: python3 collect_data_ids.py
"""

from flask import Flask, request, jsonify
import csv
import os
import numpy as np
import torch
import torch.nn as nn
import joblib
import time
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── Config ───────────────────────────────────────────────
DATA_DIR     = "data"
MODELS_DIR   = "models"
LOG_FILE     = "data/ota_attack_log.csv"
COMBINED_FILE = "data/dataset.csv"
FEATURES     = ["temperature", "humidity", "movement",
                "sound_level", "battery", "fuzz", "interval"]

HEADERS = ["timestamp", "temperature", "humidity", "movement",
           "sound_level", "battery", "fuzz", "interval",
           "label", "ids_detected", "ae_error", "iso_score"]

os.makedirs(DATA_DIR, exist_ok=True)

# ── Load IDS Models ──────────────────────────────────────
print("\n" + "=" * 60)
print("  IoT GAN-IDS — Phase 7: Live IDS Server")
print("=" * 60)
print("\n  Loading IDS models...")

# Scalers
if os.path.exists(f"{MODELS_DIR}/new_ids_scaler.pkl"):
    new_scaler = joblib.load(f"{MODELS_DIR}/new_ids_scaler.pkl")
    print("    ✓ new_ids_scaler.pkl")
else:
    from sklearn.preprocessing import StandardScaler
    new_scaler = StandardScaler()
    df = __import__('pandas').read_csv(COMBINED_FILE)
    normal = df[df["label"] == 0][FEATURES].values
    new_scaler.fit(normal)
    print("    ✓ fitted new scaler on normal data")

if os.path.exists(f"{MODELS_DIR}/scaler.pkl"):
    iso_scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    print("    ✓ scaler.pkl (isolation forest)")
else:
    from sklearn.preprocessing import StandardScaler
    iso_scaler = StandardScaler()
    df = __import__('pandas').read_csv(COMBINED_FILE)
    normal = df[df["label"] == 0][FEATURES].values
    iso_scaler.fit(normal)
    print("    ✓ fitted iso scaler on normal data")

iso_model = joblib.load(f"{MODELS_DIR}/isolation_forest.pkl")
print("    ✓ isolation_forest.pkl")

# Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16), nn.ReLU(),
            nn.Linear(16, 8),         nn.ReLU(),
            nn.Linear(8, 4))
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),          nn.ReLU(),
            nn.Linear(8, 16),         nn.ReLU(),
            nn.Linear(16, input_dim))
    def forward(self, x):
        return self.decoder(self.encoder(x))

ae_model = Autoencoder(len(FEATURES))
ae_path_candidates = [f"{MODELS_DIR}/autoencoder.pth",
                      f"{MODELS_DIR}/tiny_autoencoder.pth"]
ae_loaded = False
for ae_path in ae_path_candidates:
    if os.path.exists(ae_path):
        try:
            ae_model.load_state_dict(
                torch.load(ae_path, weights_only=True))
            ae_loaded = True
            print(f"    ✓ {ae_path}")
            break
        except Exception:
            pass

if not ae_loaded:
    print("    ! Autoencoder not found — training quick model...")
    ae_opt = torch.optim.Adam(ae_model.parameters(), lr=0.001)
    ae_loss_fn = nn.MSELoss()
    import pandas as pd
    df = pd.read_csv(COMBINED_FILE)
    normal_data = df[df["label"] == 0][FEATURES].values
    normal_scaled = new_scaler.transform(normal_data)
    X_ae = torch.FloatTensor(normal_scaled)
    for epoch in range(100):
        ae_model.train()
        ae_opt.zero_grad()
        out = ae_model(X_ae)
        loss = ae_loss_fn(out, X_ae)
        loss.backward()
        ae_opt.step()
    print("    ✓ autoencoder trained (100 epochs)")

ae_model.eval()

# Calculate AE threshold from normal data
import pandas as pd
df = pd.read_csv(COMBINED_FILE)
normal_data = df[df["label"] == 0][FEATURES].values
normal_scaled = new_scaler.transform(normal_data)

with torch.no_grad():
    t = torch.FloatTensor(normal_scaled)
    out = ae_model(t)
    ae_normal_errors = torch.mean((t - out) ** 2, dim=1).numpy()

ae_threshold = np.percentile(ae_normal_errors, 95)
print(f"    AE threshold: {ae_threshold:.6f}")

print("  All models loaded!\n")

# ── Statistics tracking ──────────────────────────────────
stats = {
    "total_packets":  0,
    "total_detected": 0,
    "total_evaded":   0,
    "normal_flagged": 0,
    "attack_detected": 0,
}

# ── Temporal History ─────────────────────────────────────
# Store tuples of (timestamp_unix, temperature)
temp_history = []
MAX_TEMP_DRIFT_PER_10S = 2.0  # max 2 degrees change allowed in 10 seconds

# ── Initialize log file ─────────────────────────────────
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow(HEADERS)

# ═════════════════════════════════════════════════════════
#  IDS DETECTION FUNCTION
# ═════════════════════════════════════════════════════════
def run_ids(features_raw):
    """
    Run ensemble IDS on a single sample.
    Returns: (detected: bool, ae_error: float, iso_score: float)
    """
    features = np.array(features_raw).reshape(1, -1)
    
    # Scale for autoencoder
    scaled = new_scaler.transform(features)
    
    # ── Autoencoder ──
    with torch.no_grad():
        t   = torch.FloatTensor(scaled)
        out = ae_model(t)
        ae_error = torch.mean((t - out) ** 2, dim=1).item()
    
    ae_vote = 2 if ae_error > ae_threshold else 0  # 2 votes (weighted)
    
    # ── Isolation Forest ──
    iso_input = iso_scaler.transform(features)
    iso_pred  = iso_model.predict(iso_input)[0]
    iso_score = iso_model.score_samples(iso_input)[0]
    iso_vote  = 1 if iso_pred == -1 else 0  # 1 vote
    
    # ── Ensemble: attack if >= 2 votes ──
    total_votes = ae_vote + iso_vote
    
    # ── Physical Constraints (Temporal) ──
    global temp_history
    current_time = time.time()
    current_temp = features_raw[0]
    
    temp_history.append((current_time, current_temp))
    
    # Remove readings older than 10 seconds
    temp_history = [x for x in temp_history if current_time - x[0] <= 10.0]
    
    # Check max drift within the last 10 seconds
    if len(temp_history) > 1:
        min_temp_10s = min([x[1] for x in temp_history])
        max_temp_10s = max([x[1] for x in temp_history])
        if max_temp_10s - min_temp_10s > MAX_TEMP_DRIFT_PER_10S:
            total_votes += 2  # Immediate flag for physical impossibility
            
    detected = total_votes >= 2
    
    return detected, ae_error, iso_score


# ═════════════════════════════════════════════════════════
#  ENDPOINTS
# ═════════════════════════════════════════════════════════

@app.route("/data", methods=["POST"])
def receive_data():
    """
    Receives sensor data, runs IDS, logs results,
    and returns detection result to ESP32.
    """
    try:
        d = request.get_json()
        temperature = float(d.get("temperature", 25.0))
        humidity    = float(d.get("humidity", 60.0))
        movement    = int(d.get("movement", 0))
        sound_level = float(d.get("sound_level", 40.0))
        battery     = float(d.get("battery", 80.0))
        fuzz        = int(d.get("fuzz", 0))
        interval    = int(d.get("interval", 1000))
        timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        features = [temperature, humidity, movement,
                    sound_level, battery, fuzz, interval]
        
        # ── Run IDS ──────────────────────────────────
        detected, ae_error, iso_score = run_ids(features)
        
        # ── Update stats ─────────────────────────────
        stats["total_packets"] += 1
        label = 1 if fuzz >= 1 else 0
        
        if detected:
            stats["total_detected"] += 1
            if label == 0:
                stats["normal_flagged"] += 1
            else:
                stats["attack_detected"] += 1
        else:
            stats["total_evaded"] += 1
        
        # ── Log to CSV ───────────────────────────────
        row = [timestamp, temperature, humidity, movement,
               sound_level, battery, fuzz, interval,
               label, int(detected), f"{ae_error:.6f}",
               f"{iso_score:.6f}"]
        
        with open(LOG_FILE, "a", newline="") as f:
            csv.writer(f).writerow(row)
        
        # ── Console output ───────────────────────────
        evasion_pct = (stats["total_evaded"] / stats["total_packets"] 
                       * 100 if stats["total_packets"] > 0 else 0)
        
        status_icon = "🚨 DETECTED" if detected else "✅ EVADED  "
        print(f"  [{status_icon}] #{stats['total_packets']:4d} | "
              f"T={temperature:5.1f} H={humidity:5.1f} "
              f"fuzz={fuzz} | "
              f"AE={ae_error:.4f} | "
              f"Evasion: {evasion_pct:.1f}% "
              f"({stats['total_evaded']}/{stats['total_packets']})")
        
        # ── Return result to ESP32 ───────────────────
        return jsonify({
            "status":    "saved",
            "detected":  int(detected),
            "ae_error":  round(ae_error, 6),
            "iso_score": round(iso_score, 6),
            "label":     label,
            "total":     stats["total_packets"]
        }), 200
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return jsonify({"error": str(e)}), 400


@app.route("/results", methods=["GET"])
def results():
    """Live statistics dashboard."""
    total = stats["total_packets"]
    evasion_rate = (stats["total_evaded"] / total * 100 
                    if total > 0 else 0)
    detection_rate = (stats["total_detected"] / total * 100 
                      if total > 0 else 0)
    
    return jsonify({
        "total_packets":   total,
        "detected":        stats["total_detected"],
        "evaded":          stats["total_evaded"],
        "detection_rate":  f"{detection_rate:.1f}%",
        "evasion_rate":    f"{evasion_rate:.1f}%",
        "normal_flagged":  stats["normal_flagged"],
        "attack_detected": stats["attack_detected"],
        "ae_threshold":    float(ae_threshold),
    })


@app.route("/reset", methods=["POST"])
def reset_stats():
    """Reset statistics counters."""
    for key in stats:
        stats[key] = 0
    return jsonify({"status": "reset", "message": "Stats cleared"})


@app.route("/status", methods=["GET"])
def status():
    """Backward compatible with original collect_data.py."""
    return jsonify({
        "total_packets":  stats["total_packets"],
        "detected":       stats["total_detected"],
        "evaded":         stats["total_evaded"],
        "ids_active":     True,
        "ae_threshold":   float(ae_threshold),
    })


# ═════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  Server Configuration:")
    print(f"    Listening on   : http://0.0.0.0:8080")
    print(f"    Data endpoint  : POST /data")
    print(f"    Results        : GET  /results")
    print(f"    Reset stats    : POST /reset")
    print(f"    Attack log     : {LOG_FILE}")
    print(f"    AE threshold   : {ae_threshold:.6f}")
    print()
    print("  Waiting for ESP32 packets...")
    print("=" * 60 + "\n")
    
    app.run(host="0.0.0.0", port=8080, debug=False)
