from flask import Flask, request, jsonify
import csv
import os
from datetime import datetime

app = Flask(__name__)

NORMAL_FILE   = "data/normal_traffic.csv"
ATTACK_FILE   = "data/attack_traffic.csv"
COMBINED_FILE = "data/dataset.csv"
HEADERS = ["timestamp","temperature","humidity","movement",
           "sound_level","battery","fuzz","interval","label"]

os.makedirs("data", exist_ok=True)

def init_csv(filepath):
    if not os.path.exists(filepath):
        with open(filepath, "w", newline="") as f:
            csv.writer(f).writerow(HEADERS)

init_csv(NORMAL_FILE)
init_csv(ATTACK_FILE)
init_csv(COMBINED_FILE)

counts = {"normal": 0, "attack": 0}

def save_row(filepath, row):
    with open(filepath, "a", newline="") as f:
        csv.writer(f).writerow(row)

@app.route("/data", methods=["POST"])
def receive_data():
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
        label = 1 if fuzz >= 1 else 0
        row = [timestamp,temperature,humidity,movement,
               sound_level,battery,fuzz,interval,label]
        if label == 0:
            save_row(NORMAL_FILE, row)
            counts["normal"] += 1
        else:
            save_row(ATTACK_FILE, row)
            counts["attack"] += 1
        save_row(COMBINED_FILE, row)
        total = counts["normal"] + counts["attack"]
        print(f"[{'ATTACK' if label==1 else 'NORMAL'}] "
              f"Temp={temperature} Hum={humidity} Sound={sound_level} | "
              f"Normal={counts['normal']} Attack={counts['attack']} Total={total}")
        return jsonify({"status":"saved","label":label,"total":total}), 200
    except Exception as e:
        print(f"ERROR: {e}")
        return jsonify({"error": str(e)}), 400

@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "normal_rows":  counts["normal"],
        "attack_rows":  counts["attack"],
        "total":        counts["normal"] + counts["attack"],
        "message":      "Keep collecting until total reaches 2000+"
    })

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  IoT GAN-IDS — Phase 1: Data Collection")
    print("="*50)
    print("  Listening on  : http://0.0.0.0:8080")
    print("  Status check  : http://localhost:8080/status")
    print("  Stop when you have 2000+ rows (Ctrl+C)")
    print("="*50 + "\n")
    app.run(host="0.0.0.0", port=8080, debug=False)
