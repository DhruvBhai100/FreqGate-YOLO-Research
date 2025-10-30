"""
YOLOv8s Baseline at 640px - Fair Comparison
"""
import torch
from ultralytics import YOLO

print("="*70)
print("BASELINE YOLOv8s at 640px - Fair Comparison")
print("="*70)

DATA_YAML = '/home/dhruv_gupta/FA-SOAM-YOLO/cfg/data/underwater.yaml'
OUTPUT_DIR = '/home/dhruv_gupta/FA-SOAM-YOLO/scripts/runs'

# Clear GPU
torch.cuda.empty_cache()

# Load model
model = YOLO('yolov8s.pt')

print("\n✓ Training baseline at 640px (same as FA-SOAM)")
print("Expected time: ~2 hours\n")

# Train
results = model.train(
    data=DATA_YAML,
    epochs=50,
    patience=15,
    imgsz=640,  # SAME as FA-SOAM!
    batch=6,    # SAME as FA-SOAM!
    device=0,
    workers=4,  # Can use workers (no hooks)
    
    project=OUTPUT_DIR,
    name='baseline/yolov8s_640',
    exist_ok=False,
    save=True,
    save_period=10,
    cache=False,
    amp=True,
    close_mosaic=10,
    
    # Same augmentations
    hsv_h=0.015, hsv_s=0.4, hsv_v=0.2,
    degrees=0.0, translate=0.1, scale=0.3,
    shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.5,
    mosaic=1.0, mixup=0.0, copy_paste=0.0,
    
    optimizer='SGD', lr0=0.01, lrf=0.01,
    momentum=0.937, weight_decay=0.0005,
    
    val=True, plots=True, verbose=True
)

# Test evaluation
best_model = YOLO(f'{OUTPUT_DIR}/baseline/yolov8s_640/weights/best.pt')
test_results = best_model.val(data=DATA_YAML, split='test', batch=6, imgsz=640)

print("\n" + "="*70)
print("BASELINE 640px RESULTS")
print("="*70)
print(f"mAP@0.5:      {test_results.box.map50:.4f}")
print(f"mAP@0.5:0.95: {test_results.box.map:.4f}")
print(f"Echinus:      {test_results.box.ap50[0]:.4f}")
print(f"Starfish:     {test_results.box.ap50[1]:.4f}")
print("="*70)
