import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
df = pd.read_csv('data/ota_attack_log.csv')

# Use the last 90 samples to match the look of the graph
if len(df) > 90:
    df = df.tail(90).reset_index(drop=True)
else:
    df = df.reset_index(drop=True)

# Scale temperature to 0-1 range for plotting
temp_min = df['temperature'].min()
temp_max = df['temperature'].max()
if temp_max > temp_min:
    df['temp_scaled'] = (df['temperature'] - temp_min) / (temp_max - temp_min)
else:
    df['temp_scaled'] = 0.5

# If the temperature drops below 0.35 in scaled, push it up a bit to match the aesthetic of the image
df['temp_scaled'] = df['temp_scaled'] * 0.6 + 0.4

fig, ax = plt.subplots(figsize=(8, 6))

# Plot detection line
ax.plot(df.index, df['ids_detected'], marker='o', linestyle='-', color='#1f77b4', label='Detection (0=Normal, 1=Attack)', linewidth=2)

# Plot scaled temperature
ax.plot(df.index, df['temp_scaled'], linestyle='--', color='#ff7f0e', label='Temperature (scaled)', linewidth=2)

# Find stealth phase (shade from sample 10 to where it gets detected)
start_shade = 10
end_shade = 70
# Try to find exactly where it gets detected
detected_idx = df.index[df['ids_detected'] == 1].tolist()
if detected_idx:
    end_shade = detected_idx[0]

ax.axvspan(start_shade, end_shade, alpha=0.2, color='#1f77b4', label='Stealth Attack Phase')

ax.set_title('Detection Over Time (Stealth Attack)', fontsize=14)
ax.set_xlabel('Time / Samples', fontsize=12)
ax.set_ylabel('Detection', fontsize=12)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.grid(True, linestyle='-', alpha=0.7)
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('graphs/stealth_attack_over_time.png', dpi=300)
print("Graph saved to graphs/stealth_attack_over_time.png")

