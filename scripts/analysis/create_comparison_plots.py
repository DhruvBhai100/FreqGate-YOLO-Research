"""
Create comparison plots for paper
Includes: Baseline, SimAM, FreqGate-YOLOv8s, FreqGate-YOLOv8m
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("Creating comparison plots...")
print("="*70)

# ================================================================
# Load Results
# ================================================================

print("\n📂 Loading results...")
baseline = pd.read_csv('runs/baseline/yolov8s_640/results.csv').add_prefix('baseline_')
simam = pd.read_csv('runs/ablation/simam/results.csv').add_prefix('simam_')
freqgate_s = pd.read_csv('runs/ablation/freqgate/results.csv').add_prefix('freqgate_s_')
freqgate_m = pd.read_csv('runs/ablation/yolov8m_freqgate/results.csv').add_prefix('freqgate_m_')

# Combine (align on shortest length to avoid index issues)
min_len = min(len(baseline), len(simam), len(freqgate_s), len(freqgate_m))
data = pd.concat([
    baseline.iloc[:min_len].reset_index(drop=True),
    simam.iloc[:min_len].reset_index(drop=True),
    freqgate_s.iloc[:min_len].reset_index(drop=True),
    freqgate_m.iloc[:min_len].reset_index(drop=True)
], axis=1)

print(f"✓ Loaded {len(data)} epochs of data")
print(f"  - Baseline: {len(baseline)} epochs")
print(f"  - SimAM: {len(simam)} epochs")
print(f"  - FreqGate-YOLOv8s: {len(freqgate_s)} epochs")
print(f"  - FreqGate-YOLOv8m: {len(freqgate_m)} epochs")

# ================================================================
# Plot 1: Training Curves (4 Models)
# ================================================================

print("\n📊 Creating training curves...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Training Comparison: Baseline vs SimAM vs FreqGate', 
             fontsize=18, fontweight='bold')

# mAP@0.5
ax = axes[0, 0]
ax.plot(data['baseline_metrics/mAP50(B)'], label='Baseline (YOLOv8s)', linewidth=2, color='blue')
ax.plot(data['simam_metrics/mAP50(B)'], label='SimAM (YOLOv8s)', linewidth=2, color='orange')
ax.plot(data['freqgate_s_metrics/mAP50(B)'], label='FreqGate (YOLOv8s)', linewidth=2, color='green')
ax.plot(data['freqgate_m_metrics/mAP50(B)'], label='FreqGate (YOLOv8m)', linewidth=2.5, color='red', linestyle='--')
ax.axhline(y=0.791, color='blue', linestyle=':', alpha=0.3)
ax.axhline(y=0.799, color='green', linestyle=':', alpha=0.3)
ax.axhline(y=0.809, color='red', linestyle=':', alpha=0.3)
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('mAP@0.5', fontsize=11)
ax.set_title('mAP@0.5 Progression', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# mAP@0.5:0.95
ax = axes[0, 1]
ax.plot(data['baseline_metrics/mAP50-95(B)'], label='Baseline (YOLOv8s)', linewidth=2, color='blue')
ax.plot(data['simam_metrics/mAP50-95(B)'], label='SimAM (YOLOv8s)', linewidth=2, color='orange')
ax.plot(data['freqgate_s_metrics/mAP50-95(B)'], label='FreqGate (YOLOv8s)', linewidth=2, color='green')
ax.plot(data['freqgate_m_metrics/mAP50-95(B)'], label='FreqGate (YOLOv8m)', linewidth=2.5, color='red', linestyle='--')
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('mAP@0.5:0.95', fontsize=11)
ax.set_title('mAP@0.5:0.95 Progression', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Precision
ax = axes[1, 0]
ax.plot(data['baseline_metrics/precision(B)'], label='Baseline (YOLOv8s)', linewidth=2, color='blue')
ax.plot(data['simam_metrics/precision(B)'], label='SimAM (YOLOv8s)', linewidth=2, color='orange')
ax.plot(data['freqgate_s_metrics/precision(B)'], label='FreqGate (YOLOv8s)', linewidth=2, color='green')
ax.plot(data['freqgate_m_metrics/precision(B)'], label='FreqGate (YOLOv8m)', linewidth=2.5, color='red', linestyle='--')
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Precision', fontsize=11)
ax.set_title('Precision Progression', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Recall
ax = axes[1, 1]
ax.plot(data['baseline_metrics/recall(B)'], label='Baseline (YOLOv8s)', linewidth=2, color='blue')
ax.plot(data['simam_metrics/recall(B)'], label='SimAM (YOLOv8s)', linewidth=2, color='orange')
ax.plot(data['freqgate_s_metrics/recall(B)'], label='FreqGate (YOLOv8s)', linewidth=2, color='green')
ax.plot(data['freqgate_m_metrics/recall(B)'], label='FreqGate (YOLOv8m)', linewidth=2.5, color='red', linestyle='--')
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Recall', fontsize=11)
ax.set_title('Recall Progression', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_training_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_training_curves.png")

# ================================================================
# Plot 2: Final Results Bar Chart (4 Models)
# ================================================================

print("📊 Creating final results bar chart...")

fig, ax = plt.subplots(figsize=(14, 7))

metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
baseline_vals = [79.1, 60.0, 79.1, 70.2]
simam_vals = [79.1, 60.2, 82.5, 69.7]
freqgate_s_vals = [79.9, 61.2, 83.3, 74.0]
freqgate_m_vals = [80.9, 62.8, 86.1, 71.8]  # YOLOv8m results

x = np.arange(len(metrics))
width = 0.2

bars1 = ax.bar(x - 1.5*width, baseline_vals, width, label='Baseline (YOLOv8s)', color='blue', alpha=0.8)
bars2 = ax.bar(x - 0.5*width, simam_vals, width, label='SimAM (YOLOv8s)', color='orange', alpha=0.8)
bars3 = ax.bar(x + 0.5*width, freqgate_s_vals, width, label='FreqGate (YOLOv8s)', color='green', alpha=0.8)
bars4 = ax.bar(x + 1.5*width, freqgate_m_vals, width, label='FreqGate (YOLOv8m)', color='red', alpha=0.8)

# Add value labels
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=13, fontweight='bold')
ax.set_title('Final Results Comparison - All Models', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, axis='y', alpha=0.3)
ax.set_ylim(0, 95)

plt.tight_layout()
plt.savefig('comparison_final_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_final_results.png")

# ================================================================
# Plot 3: Improvement Heatmap (Updated with YOLOv8m)
# ================================================================

print("📊 Creating improvement heatmap...")

fig, ax = plt.subplots(figsize=(12, 7))

# Updated improvement data (vs baseline)
data_array = np.array([
    [0.0, 0.8, 1.8],      # mAP@0.5
    [0.2, 1.2, 2.8],      # mAP@0.5:0.95
    [3.4, 4.2, 7.0],      # Precision
    [-0.5, 3.8, 1.6]      # Recall
])

sns.heatmap(data_array, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
            xticklabels=['SimAM', 'FreqGate-S', 'FreqGate-M'],
            yticklabels=['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall'],
            cbar_kws={'label': 'Improvement (%)'},
            ax=ax, linewidths=2, linecolor='white', annot_kws={'fontsize': 11, 'fontweight': 'bold'})

ax.set_title('Improvement Over Baseline (%)', fontsize=16, fontweight='bold')
ax.set_xlabel('Model Variant', fontsize=12, fontweight='bold')
ax.set_ylabel('Metric', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('comparison_improvements.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_improvements.png")

# ================================================================
# Plot 4: Model Scaling Analysis (BONUS - NEW!)
# ================================================================

print("📊 Creating model scaling analysis...")

fig, ax = plt.subplots(figsize=(10, 6))

models = ['YOLOv8s\nBaseline', 'YOLOv8s\n+SimAM', 'YOLOv8s\n+FreqGate', 'YOLOv8m\n+FreqGate']
params = [11.1, 11.1, 11.1, 25.8]  # Million parameters
map50 = [79.1, 79.1, 79.9, 80.9]

colors = ['blue', 'orange', 'green', 'red']
scatter = ax.scatter(params, map50, s=400, c=colors, alpha=0.6, edgecolors='black', linewidths=2)

for i, (p, m, model) in enumerate(zip(params, map50, models)):
    ax.annotate(f'{model}\n{m}% mAP', (p, m), 
                textcoords="offset points", xytext=(0, 15), 
                ha='center', fontsize=9, fontweight='bold')

ax.set_xlabel('Model Parameters (Millions)', fontsize=12, fontweight='bold')
ax.set_ylabel('mAP@0.5 (%)', fontsize=12, fontweight='bold')
ax.set_title('FreqGate Scaling Analysis: Parameters vs Performance', 
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xlim(10, 27)
ax.set_ylim(78.5, 81.5)

plt.tight_layout()
plt.savefig('comparison_scaling.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_scaling.png")

# ================================================================
# Summary Table
# ================================================================

print("\n" + "="*70)
print("📊 FINAL RESULTS SUMMARY")
print("="*70)

summary = pd.DataFrame({
    'Model': ['Baseline (YOLOv8s)', 'SimAM (YOLOv8s)', 'FreqGate (YOLOv8s)', 'FreqGate (YOLOv8m)'],
    'mAP@0.5': [79.1, 79.1, 79.9, 80.9],
    'mAP@0.5:0.95': [60.0, 60.2, 61.2, 62.8],
    'Precision': [79.1, 82.5, 83.3, 86.1],
    'Recall': [70.2, 69.7, 74.0, 71.8],
    'Parameters (M)': [11.1, 11.1, 11.1, 25.8]
})

print(summary.to_string(index=False))

print("\n" + "="*70)
print("✅ All comparison plots created successfully!")
print("="*70)
print("\nGenerated files:")
print("  1. comparison_training_curves.png")
print("  2. comparison_final_results.png")
print("  3. comparison_improvements.png")
print("  4. comparison_scaling.png (NEW!)")
print("="*70)

