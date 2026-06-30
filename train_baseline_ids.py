import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import joblib
import os

DATA_FILE   = "data/dataset.csv"
MODEL_FILE  = "models/isolation_forest.pkl"
SCALER_FILE = "models/scaler.pkl"
FEATURES    = ["temperature","humidity","movement","sound_level","battery","fuzz","interval"]

os.makedirs("models",  exist_ok=True)
os.makedirs("graphs",  exist_ok=True)

print("\n" + "="*50)
print("  Phase 2 — Train Baseline IDS (Isolation Forest)")
print("="*50)

df = pd.read_csv(DATA_FILE)
print(f"\nTotal rows  : {len(df)}")
print(f"Normal rows : {len(df[df['label']==0])}")
print(f"Attack rows : {len(df[df['label']==1])}")

X          = df[FEATURES]
y          = df["label"]
X_normal   = df[df["label"]==0][FEATURES]

scaler          = StandardScaler()
X_normal_scaled = scaler.fit_transform(X_normal)
X_all_scaled    = scaler.transform(X)

model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
model.fit(X_normal_scaled)

joblib.dump(model,  MODEL_FILE)
joblib.dump(scaler, SCALER_FILE)
print(f"\nModel saved  → {MODEL_FILE}")
print(f"Scaler saved → {SCALER_FILE}")

raw_preds   = model.predict(X_all_scaled)
predictions = [1 if p == -1 else 0 for p in raw_preds]
true_labels = y.tolist()

accuracy = accuracy_score(true_labels, predictions)
f1       = f1_score(true_labels, predictions, zero_division=0)
cm       = confusion_matrix(true_labels, predictions)

print(f"\nAccuracy : {accuracy*100:.1f}%")
print(f"F1 Score : {f1:.3f}")
print(f"\nConfusion Matrix:")
print(f"TN={cm[0][0]}  FP={cm[0][1]}")
print(f"FN={cm[1][0]}  TP={cm[1][1]}")
print(f"\n{classification_report(true_labels, predictions, target_names=['Normal','Attack'])}")

fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='#0d1117')
fig.suptitle("Phase 2 — Baseline IDS Performance", fontsize=13, color='white', fontweight='bold')

def style(ax, title):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=9)
    ax.tick_params(colors='#8b949e')
    for s in ax.spines.values(): s.set_edgecolor('#30363d')
    ax.grid(True, alpha=0.2)

ax = axes[0]
ax.hist(df[df['label']==0]['temperature'], bins=25, alpha=0.7, color='#2196F3', label='Normal')
ax.hist(df[df['label']==1]['temperature'], bins=25, alpha=0.7, color='#F44336', label='Attack')
ax.set_xlabel("Temperature", color='#8b949e', fontsize=8)
ax.legend(fontsize=8, facecolor='#222', labelcolor='white')
style(ax, "Temperature Distribution")

ax = axes[1]
ax.imshow(cm, cmap='Blues')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Pred Normal','Pred Attack'], color='#8b949e', fontsize=8)
ax.set_yticklabels(['True Normal','True Attack'], color='#8b949e', fontsize=8)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i][j]), ha='center', va='center', color='white', fontsize=16, fontweight='bold')
style(ax, f"Confusion Matrix (Acc: {accuracy*100:.1f}%)")

ax = axes[2]
samples = range(len(predictions))
ax.plot(samples, true_labels,  color='#F44336', linewidth=0.8, alpha=0.6, label='True Label')
ax.plot(samples, predictions,  color='#FF9800', linewidth=0.8, alpha=0.8, label='Predicted')
ax.set_xlabel("Sample", color='#8b949e', fontsize=8)
ax.set_ylabel("0=Normal 1=Attack", color='#8b949e', fontsize=8)
ax.legend(fontsize=8, facecolor='#222', labelcolor='white')
style(ax, "Detection Timeline")

plt.tight_layout()
plt.savefig("graphs/phase2_baseline.png", dpi=150, bbox_inches='tight', facecolor='#0d1117')
print("\nGraph saved → graphs/phase2_baseline.png")

print("\n" + "="*50)
print(f"  Baseline IDS accuracy: {accuracy*100:.1f}%")
print("  Next → Phase 3: GAN attack to break this model")
print("="*50 + "\n")
