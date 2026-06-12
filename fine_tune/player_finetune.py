from ultralytics import YOLO
import torch

def main():
    print("🚀 Starting training...")

    # Check GPU
    if torch.cuda.is_available():
        print("✅ GPU detected:", torch.cuda.get_device_name(0))
        device = 0
    else:
        print("⚠️ No GPU detected, using CPU (VERY SLOW)")
        device = "cpu"

    # Load pretrained YOLOv8s
    model = YOLO("models/yolov8s.pt")

    # Train
    model.train(
        data="football-players-detection.v1i.yolov8/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device=device,
        name="football_detector",
        pretrained=True,

        # Augmentations (important for ball detection)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        mosaic=1.0
    )

    print("✅ Training completed!")

if __name__ == "__main__":
    main()