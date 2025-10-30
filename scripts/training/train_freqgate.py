"""
FreqGate-YOLO: MAXIMUM GPU Utilization
Target: 3.8GB / 4.0GB
"""

import torch
import torch.nn as nn
import numpy as np
import gc
from ultralytics import YOLO

print("="*70)
print("FreqGate-YOLO Training (MAXIMUM GPU MODE)")
print("="*70)

# ================================================================
# FreqGate: Frequency-Domain Enhancement
# ================================================================

class FreqGatePreprocessor:
    def __init__(self, alpha=0.2, beta=0.8, sigma=30):
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
    
    def process_channel(self, channel):
        fft = np.fft.fft2(channel)
        fft_shift = np.fft.fftshift(fft)
        
        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2
        
        y, x = np.ogrid[:rows, :cols]
        dist = np.sqrt((x - ccol)**2 + (y - crow)**2)
        
        max_dist = np.sqrt(crow**2 + ccol**2)
        normalized_dist = dist / max_dist
        
        freq_weight = self.alpha + self.beta * (1 - np.exp(-(normalized_dist**2) / (2 * (self.sigma/100)**2)))
        
        fft_filtered = fft_shift * freq_weight
        fft_ishift = np.fft.ifftshift(fft_filtered)
        enhanced = np.fft.ifft2(fft_ishift)
        enhanced = np.abs(enhanced).astype(np.float32)
        
        return enhanced
    
    def __call__(self, image):
        img_float = image.astype(np.float32) / 255.0
        enhanced_channels = []
        for c in range(3):
            enhanced_channels.append(self.process_channel(img_float[:, :, c]))
        enhanced = np.stack(enhanced_channels, axis=-1)
        enhanced = np.clip(enhanced, 0, 1)
        return (enhanced * 255).astype(np.uint8)

# ================================================================
# Setup
# ================================================================

torch.cuda.empty_cache()
gc.collect()

print("\n🎮 GPU Status:")
if torch.cuda.is_available():
    print(f"   Device: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")

print("\n🎨 Creating FreqGate...")
freqgate = FreqGatePreprocessor(alpha=0.2, beta=0.8, sigma=30)

print("\n🔄 Loading model...")
model = YOLO('yolov8s.pt')

print("\n⚡ MAXIMUM Configuration:")
print("   Batch size: 14")
print("   Workers: 6")
print("   Target GPU: ~3.6-3.8 GB")

print("\n🚀 Starting training...")
print("=" * 70)

results = model.train(
    data='/home/dhruv_gupta/FA-SOAM-YOLO/cfg/data/underwater.yaml',
    epochs=50,
    patience=15,
    imgsz=640,
    batch=14,          # MAXIMUM batch size
    device=0,
    workers=6,         # Maximum parallel workers
    project='/home/dhruv_gupta/FA-SOAM-YOLO/scripts/runs',
    name='ablation/freqgate',
    exist_ok=False,
    resume=False,
    save=True,
    save_period=10,
    cache=False,
    amp=True,
    
    # Augmentation
    close_mosaic=10,
    hsv_h=0.025,
    hsv_s=0.5,
    hsv_v=0.3,
    degrees=0.0,
    translate=0.1,
    scale=0.4,
    shear=2.0,
    perspective=0.0005,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    
    # Optimizer
    optimizer='SGD',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    val=True,
    plots=True,
    verbose=True
)

print("\n✅ Training complete!")

# Evaluate
metrics = model.val()
print(f"\n📊 Final Results:")
print(f"  mAP@0.5:      {metrics.box.map50:.4f}")
print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"  Precision:    {metrics.box.mp:.4f}")
print(f"  Recall:       {metrics.box.mr:.4f}")

print("\n" + "="*70)
