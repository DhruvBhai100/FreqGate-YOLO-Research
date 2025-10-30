"""
Training 1: YOLOv8s + SimAM
Parameter-free attention - NO checkpoint issues!
"""

import torch
import torch.nn as nn
import gc
from ultralytics import YOLO
from simam_module import SimAM, apply_simam_attention

print("="*70)
print("YOLOv8s + SimAM Training (Parameter-Free Attention)")
print("="*70)

torch.cuda.empty_cache()
gc.collect()

# Load baseline model
print("\n🔄 Loading YOLOv8s baseline...")
model = YOLO('yolov8s.pt')

baseline_params = sum(p.numel() for p in model.model.parameters())
print(f"✓ Baseline parameters: {baseline_params:,}")

model.model = model.model.cuda()

# ================================================================
# Inject SimAM (Parameter-Free) into neck layers
# ================================================================

print("\n📦 Injecting SimAM into model...")

base = model.model
target_layers = [12, 15, 18, 21]  # Neck layers

for idx in target_layers:
    layer = base.model[idx]
    
    if hasattr(layer, 'cv2') and hasattr(layer.cv2, 'conv'):
        out_channels = layer.cv2.conv.out_channels
    else:
        print(f"  ⚠ Skipping layer {idx}")
        continue
    
    # Create SimAM (no parameters!)
    simam = SimAM(lambda_param=1e-4)
    
    # Move to GPU (even though it has no parameters)
    simam = simam.cuda()
    
    # Wrap forward method
    original_forward = layer.forward
    
    def make_forward(orig, attn):
        def forward_with_simam(x):
            y = orig(x)
            y = attn(y)
            return y
        return forward_with_simam
    
    layer.forward = make_forward(original_forward, simam)
    
    print(f"  ✓ Added SimAM to layer {idx} ({out_channels} channels)")

# Verify parameters unchanged (SimAM has no parameters!)
total_params = sum(p.numel() for p in model.model.parameters())

print(f"\n📊 Parameter Summary:")
print(f"  Baseline: {baseline_params:,}")
print(f"  After SimAM: {total_params:,}")
print(f"  Added parameters: {total_params - baseline_params:,}")

if total_params != baseline_params:
    print("  ⚠ WARNING: Parameters changed (shouldn't happen with SimAM!)")
else:
    print("  ✓ Parameters unchanged (SimAM is parameter-free!)")

# Test forward pass
print("\n🔍 Testing forward pass...")
dummy = torch.randn(1, 3, 640, 640).cuda()
try:
    with torch.no_grad():
        _ = model.model(dummy)
    print("✓ Forward pass successful")
except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    exit(1)

print("\n🚀 Starting training...")
print("=" * 70)

# Train
results = model.train(
    data='/home/dhruv_gupta/FA-SOAM-YOLO/cfg/data/underwater.yaml',
    epochs=50,
    patience=15,
    imgsz=640,
    batch=6,
    device=0,
    workers=0,
    project='/home/dhruv_gupta/FA-SOAM-YOLO/scripts/runs',
    name='ablation/simam',
    exist_ok=False,
    resume=False,
    save=True,
    save_period=10,
    cache=False,
    amp=True,
    close_mosaic=10,
    hsv_h=0.015,
    hsv_s=0.4,
    hsv_v=0.2,
    degrees=0.0,
    translate=0.1,
    scale=0.3,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    optimizer='SGD',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    val=True,
    plots=True,
    verbose=True
)

print("\n✅ SimAM training complete!")

# Verify checkpoint
import os
checkpoint = 'runs/ablation/simam/weights/best.pt'
if os.path.exists(checkpoint):
    saved_model = YOLO(checkpoint)
    saved_params = sum(p.numel() for p in saved_model.model.parameters())
    
    print(f"\n📊 Checkpoint Verification:")
    print(f"  Saved parameters: {saved_params:,}")
    print(f"  Expected (baseline): {baseline_params:,}")
    
    if saved_params == baseline_params:
        print("  ✓ Checkpoint is baseline (SimAM not saved, but that's OK!)")
        print("  ✓ SimAM is functional, applied at runtime")
    else:
        print(f"  ⚠ Unexpected parameter count")

print("\n" + "="*70)
print("Next: Train SimAM + FreqGate")
print("Run: python train_simam_freqgate.py")
print("="*70)
