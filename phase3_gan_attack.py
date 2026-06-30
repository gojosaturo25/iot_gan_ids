"""
PHASE 3 — GAN Attack
=====================
This script trains a GAN (Generative Adversarial Network) that:
  1. Studies your normal ESP32 sensor data
  2. Learns the EXACT statistical pattern of normal traffic
  3. Generates FAKE sensor data that looks 100% normal to the IDS
  4. Tests it against the Isolation Forest model
  5. Shows how detection rate drops from 95% to near 0%

Two neural networks fighting each other:
  Generator     → tries to create fake data that fools the IDS
  Discriminator → tries to tell real normal data from fake data

Run this AFTER train_baseline_ids.py
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ── Config ───────────────────────────────────────────────
DATA_FILE    = "data/dataset.csv"
IDS_MODEL    = "models/isolation_forest.pkl"
IDS_SCALER   = "models/scaler.pkl"
GAN_DIR      = "models"
GRAPHS_DIR   = "graphs"
EPOCHS       = 1000
BATCH_SIZE   = 64
LATENT_DIM   = 16      # noise input size for generator
LR           = 0.0002

FEATURES = ["temperature", "humidity", "movement",
            "sound_level", "battery", "fuzz", "interval"]

os.makedirs(GAN_DIR,   exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

print("\n" + "="*55)
print("  IoT GAN-IDS — Phase 3: GAN Attack")
print("="*55)

# ─────────────────────────────────────────────────────────
# STEP 1: Load Data
# ─────────────────────────────────────────────────────────
print("\n[1/6] Loading data...")
df = pd.read_csv(DATA_FILE)

# GAN trains ONLY on normal data
# It learns what normal looks like, then mimics it
normal_data = df[df["label"] == 0][FEATURES].values
attack_data = df[df["label"] == 1][FEATURES].values

print(f"      Normal samples for GAN training : {len(normal_data)}")
print(f"      Attack samples (for comparison) : {len(attack_data)}")

# ─────────────────────────────────────────────────────────
# STEP 2: Scale Data
# ─────────────────────────────────────────────────────────
print("\n[2/6] Scaling data...")
gan_scaler = StandardScaler()
normal_scaled = gan_scaler.fit_transform(normal_data)
joblib.dump(gan_scaler, "models/gan_scaler.pkl")

# Convert to PyTorch tensors
real_tensor = torch.FloatTensor(normal_scaled)
n_features  = real_tensor.shape[1]
print(f"      Feature dimensions : {n_features}")

# ─────────────────────────────────────────────────────────
# STEP 3: Define Generator and Discriminator
# ─────────────────────────────────────────────────────────
print("\n[3/6] Building GAN architecture...")

class Generator(nn.Module):
    """
    Takes random noise → outputs fake sensor data
    that looks statistically identical to normal traffic
    """
    def __init__(self):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 32),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(32),
            nn.Linear(32, 64),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(64),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, n_features),
            nn.Tanh()             # output in [-1, 1] range
        )

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    """
    Takes sensor data → outputs probability that it is REAL normal data
    1.0 = definitely real normal data
    0.0 = definitely fake
    """
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()          # output probability 0-1
        )

    def forward(self, x):
        return self.model(x)


G = Generator()
D = Discriminator()

g_optimizer = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
d_optimizer = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
criterion   = nn.BCELoss()

print(f"      Generator     : {sum(p.numel() for p in G.parameters())} parameters")
print(f"      Discriminator : {sum(p.numel() for p in D.parameters())} parameters")

# ─────────────────────────────────────────────────────────
# STEP 4: Train GAN
# ─────────────────────────────────────────────────────────
print(f"\n[4/6] Training GAN for {EPOCHS} epochs...")
print("      (Generator learns to mimic normal sensor data)")
print()

g_losses = []
d_losses = []
evasion_rates = []

# Load IDS model to test evasion during training
ids_model  = joblib.load(IDS_MODEL)
ids_scaler = joblib.load(IDS_SCALER)

for epoch in range(EPOCHS):
    # ── Shuffle and batch real data ───────────────────────
    idx         = torch.randperm(len(real_tensor))
    real_batch  = real_tensor[idx[:BATCH_SIZE]]
    batch_size  = real_batch.shape[0]

    # ── Real and fake labels ──────────────────────────────
    real_labels = torch.ones(batch_size, 1)
    fake_labels = torch.zeros(batch_size, 1)

    # ════════════════════════════════════════════════════
    # Train Discriminator
    # Goal: correctly identify real vs fake data
    # ════════════════════════════════════════════════════
    d_optimizer.zero_grad()

    # Loss on real data (should predict 1)
    real_output = D(real_batch)
    d_loss_real = criterion(real_output, real_labels)

    # Generate fake data
    noise      = torch.randn(batch_size, LATENT_DIM)
    fake_data  = G(noise)

    # Loss on fake data (should predict 0)
    fake_output = D(fake_data.detach())
    d_loss_fake = criterion(fake_output, fake_labels)

    d_loss = d_loss_real + d_loss_fake
    d_loss.backward()
    d_optimizer.step()

    # ════════════════════════════════════════════════════
    # Train Generator
    # Goal: fool the discriminator into thinking fake = real
    # ════════════════════════════════════════════════════
    g_optimizer.zero_grad()

    noise      = torch.randn(batch_size, LATENT_DIM)
    fake_data  = G(noise)
    g_output   = D(fake_data)

    # Generator wants discriminator to output 1 (think it's real)
    g_loss = criterion(g_output, real_labels)
    g_loss.backward()
    g_optimizer.step()

    g_losses.append(g_loss.item())
    d_losses.append(d_loss.item())

    # ── Every 100 epochs: test evasion against real IDS ──
    if (epoch + 1) % 100 == 0:
        G.eval()
        with torch.no_grad():
            test_noise    = torch.randn(200, LATENT_DIM)
            fake_samples  = G(test_noise).numpy()

        # Inverse scale back to original feature space
        fake_original = gan_scaler.inverse_transform(fake_samples)

        # Test against Isolation Forest IDS
        fake_scaled   = ids_scaler.transform(fake_original)
        predictions   = ids_model.predict(fake_scaled)
        # -1 = anomaly (detected), 1 = normal (evaded)
        evaded        = np.sum(predictions == 1)
        evasion_rate  = evaded / len(predictions) * 100

        evasion_rates.append(evasion_rate)

        print(f"      Epoch {epoch+1:4d}/{EPOCHS} | "
              f"G_loss={g_loss.item():.4f} | "
              f"D_loss={d_loss.item():.4f} | "
              f"Evasion Rate={evasion_rate:.1f}%")
        G.train()

# ─────────────────────────────────────────────────────────
# STEP 5: Generate Final Attack Samples + Measure Results
# ─────────────────────────────────────────────────────────
print("\n[5/6] Generating final attack samples...")

G.eval()
with torch.no_grad():
    final_noise   = torch.randn(1000, LATENT_DIM)
    fake_samples  = G(final_noise).numpy()

fake_original = gan_scaler.inverse_transform(fake_samples)

# Test GAN samples against Isolation Forest
fake_ids_input  = ids_scaler.transform(fake_original)
gan_predictions = ids_model.predict(fake_ids_input)
gan_evaded      = np.sum(gan_predictions == 1)
gan_evasion     = gan_evaded / len(gan_predictions) * 100
gan_detected    = 100 - gan_evasion

# Test real attack data against Isolation Forest (for comparison)
real_attack_scaled = ids_scaler.transform(attack_data)
real_predictions   = ids_model.predict(real_attack_scaled)
real_detected_pct  = np.sum(real_predictions == -1) / len(real_predictions) * 100

# Test normal data (should be mostly not flagged)
real_normal_scaled  = ids_scaler.transform(normal_data)
normal_predictions  = ids_model.predict(real_normal_scaled)
normal_detected_pct = np.sum(normal_predictions == -1) / len(normal_predictions) * 100

print(f"\n      ╔══════════════════════════════════════╗")
print(f"      ║         ATTACK RESULTS               ║")
print(f"      ╠══════════════════════════════════════╣")
print(f"      ║ Normal traffic flagged    : {normal_detected_pct:5.1f}%  ║")
print(f"      ║ Real attack detected      : {real_detected_pct:5.1f}%  ║")
print(f"      ║ GAN attack detected       : {gan_detected:5.1f}%  ║")
print(f"      ║ GAN attack EVADED IDS     : {gan_evasion:5.1f}%  ║")
print(f"      ╚══════════════════════════════════════╝")

# Save GAN generated samples
fake_df = pd.DataFrame(fake_original, columns=FEATURES)
fake_df["label"] = 0   # GAN makes it look normal
fake_df["is_gan"] = 1  # but we know it's fake
fake_df.to_csv("data/gan_attack_samples.csv", index=False)
print(f"\n      GAN samples saved → data/gan_attack_samples.csv")

# Save GAN model
torch.save(G.state_dict(), "models/gan_generator.pth")
torch.save(D.state_dict(), "models/gan_discriminator.pth")
print(f"      GAN model saved  → models/gan_generator.pth")

# ─────────────────────────────────────────────────────────
# STEP 6: Generate Graphs
# ─────────────────────────────────────────────────────────
print("\n[6/6] Generating graphs...")

fig = plt.figure(figsize=(18, 12), facecolor='#0d1117')
fig.suptitle("Phase 3 — GAN Attack vs Isolation Forest IDS",
             fontsize=15, fontweight='bold', color='white', y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

def style_ax(ax, title):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=9, pad=8)
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.grid(True, alpha=0.2, color='#30363d')

# ── Graph 1: GAN Training Loss ───────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(g_losses, color='#2196F3', linewidth=0.8,
         alpha=0.8, label='Generator Loss')
ax1.plot(d_losses, color='#F44336', linewidth=0.8,
         alpha=0.8, label='Discriminator Loss')
ax1.set_xlabel("Epoch", color='#8b949e', fontsize=8)
ax1.set_ylabel("Loss", color='#8b949e', fontsize=8)
ax1.legend(fontsize=8, facecolor='#222', labelcolor='white')
style_ax(ax1, "GAN Training Loss Over Epochs")

# ── Graph 2: Evasion Rate over Training ──────────────────
ax2 = fig.add_subplot(gs[0, 1])
epochs_checked = [(i+1)*100 for i in range(len(evasion_rates))]
ax2.plot(epochs_checked, evasion_rates,
         color='#FF9800', linewidth=2.5,
         marker='o', markersize=6, label='Evasion Rate %')
ax2.axhline(y=50, color='red', linestyle='--',
            linewidth=1.5, alpha=0.7, label='50% threshold')
ax2.set_xlabel("Training Epoch", color='#8b949e', fontsize=8)
ax2.set_ylabel("Evasion Rate (%)", color='#8b949e', fontsize=8)
ax2.set_ylim(0, 105)
ax2.legend(fontsize=8, facecolor='#222', labelcolor='white')
style_ax(ax2, "GAN Evasion Rate vs Training Progress")

# ── Graph 3: Detection Rate Comparison ───────────────────
ax3 = fig.add_subplot(gs[0, 2])
categories  = ['Normal\nTraffic', 'Real Attack\nTraffic', 'GAN Attack\nTraffic']
detect_vals = [normal_detected_pct, real_detected_pct, gan_detected]
bar_colors  = ['#2196F3', '#4CAF50', '#F44336']
bars = ax3.bar(categories, detect_vals, color=bar_colors,
               alpha=0.85, edgecolor='#30363d', linewidth=1.2)
for bar, val in zip(bars, detect_vals):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             f'{val:.1f}%', ha='center', va='bottom',
             color='white', fontsize=10, fontweight='bold')
ax3.set_ylabel("Detection Rate (%)", color='#8b949e', fontsize=8)
ax3.set_ylim(0, 115)
style_ax(ax3, "IDS Detection Rate: Normal vs Real Attack vs GAN")

# ── Graph 4: Temperature Distribution Comparison ─────────
ax4 = fig.add_subplot(gs[1, 0])
normal_temp = df[df['label']==0]['temperature']
attack_temp = df[df['label']==1]['temperature']
gan_temp    = fake_df['temperature']
ax4.hist(normal_temp, bins=30, alpha=0.6,
         color='#2196F3', label='Normal', density=True)
ax4.hist(attack_temp, bins=30, alpha=0.6,
         color='#F44336', label='Real Attack', density=True)
ax4.hist(gan_temp,    bins=30, alpha=0.6,
         color='#FF9800', label='GAN Fake', density=True)
ax4.set_xlabel("Temperature (°C)", color='#8b949e', fontsize=8)
ax4.set_ylabel("Density", color='#8b949e', fontsize=8)
ax4.legend(fontsize=8, facecolor='#222', labelcolor='white')
style_ax(ax4, "Temperature: GAN Fake vs Normal vs Real Attack")

# ── Graph 5: Humidity Distribution Comparison ────────────
ax5 = fig.add_subplot(gs[1, 1])
ax5.hist(df[df['label']==0]['humidity'], bins=30, alpha=0.6,
         color='#2196F3', label='Normal', density=True)
ax5.hist(df[df['label']==1]['humidity'], bins=30, alpha=0.6,
         color='#F44336', label='Real Attack', density=True)
ax5.hist(fake_df['humidity'], bins=30, alpha=0.6,
         color='#FF9800', label='GAN Fake', density=True)
ax5.set_xlabel("Humidity (%)", color='#8b949e', fontsize=8)
ax5.set_ylabel("Density", color='#8b949e', fontsize=8)
ax5.legend(fontsize=8, facecolor='#222', labelcolor='white')
style_ax(ax5, "Humidity: GAN Fake vs Normal vs Real Attack")

# ── Graph 6: IDS Score Distribution ──────────────────────
ax6 = fig.add_subplot(gs[1, 2])
normal_scores = ids_model.score_samples(
    ids_scaler.transform(normal_data))
attack_scores = ids_model.score_samples(real_attack_scaled)
gan_scores    = ids_model.score_samples(fake_ids_input)

ax6.hist(normal_scores, bins=30, alpha=0.6,
         color='#2196F3', label='Normal', density=True)
ax6.hist(attack_scores, bins=30, alpha=0.6,
         color='#F44336', label='Real Attack', density=True)
ax6.hist(gan_scores,    bins=30, alpha=0.6,
         color='#FF9800', label='GAN Fake', density=True)
ax6.set_xlabel("Anomaly Score", color='#8b949e', fontsize=8)
ax6.set_ylabel("Density", color='#8b949e', fontsize=8)
ax6.legend(fontsize=8, facecolor='#222', labelcolor='white')
style_ax(ax6, "IDS Anomaly Score: Lower = More Suspicious")

plt.savefig("graphs/phase3_gan_attack.png", dpi=150,
            bbox_inches='tight', facecolor='#0d1117')
print("      Saved → graphs/phase3_gan_attack.png")
plt.show()

# ── Final Summary ─────────────────────────────────────────
print("\n" + "="*55)
print("  Phase 3 Complete — GAN Attack Results")
print("="*55)
print(f"  Baseline IDS vs real attack : {real_detected_pct:.1f}% detected")
print(f"  Baseline IDS vs GAN attack  : {gan_detected:.1f}% detected")
print(f"  GAN evasion rate            : {gan_evasion:.1f}%")
print(f"\n  This proves: existing IDS fails against AI attacks")
print(f"  Next → Phase 4: Build new IDS that catches GAN")
print("="*55 + "\n")
