from ultralytics import YOLO

# 1. Load the pretrained YOLO11 pose model
model = YOLO("yolo11n-pose.pt")

# 2. Train the model on your custom field dataset
results = model.train(
    data="./football-field-detection.v14i.yolov8/data.yaml",
    epochs=50,         # Start with 50 epochs to evaluate performance
    imgsz=640,         # Standard input image size
    device=0,          # Use device=0 for GPU, or device='cpu' if no GPU available
    project="football_pitch_keypoints",
    name="yolo11_pitch_model"
)