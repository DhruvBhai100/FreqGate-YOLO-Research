from ultralytics import YOLO

model = YOLO('yolov8m.pt')  # Medium model (larger)

results = model.train(
    data='/home/dhruv_gupta/FA-SOAM-YOLO/cfg/data/underwater.yaml',
    epochs=50,
    patience=15,
    imgsz=640,
    batch=6,     # Smaller batch (larger model)
    device=0,
    workers=4,
    project='/home/dhruv_gupta/FA-SOAM-YOLO/scripts/runs',
    name='ablation/yolov8m_freqgate',
    
    # Same FreqGate-inspired augmentation
    hsv_h=0.025,
    hsv_s=0.5,
    hsv_v=0.3,
    scale=0.4,
    shear=2.0,
    perspective=0.0005,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    
    optimizer='SGD',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    save=True,
    save_period=10,
    amp=True,
    verbose=True
)
