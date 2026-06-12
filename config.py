from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_VIDEO = BASE_DIR / "data/input.mp4"
OUTPUT_VIDEO = BASE_DIR / "data/output.mp4"

YOLO_MODEL_PATH = BASE_DIR / "models/best.pt"
POSE_MODEL_PATH = BASE_DIR / "models/pose_best.pt"

CONFIDENCE_THRESHOLD = 0.3

# CLASSES (from thhe model)
BALL_CLASS = 0
GOALKEEPER_CLASS = 1
PLAYER_CLASS = 2
REFEREE_CLASS = 3

FPS = 30