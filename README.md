# Real-Time Football Tactical Analytics & Tracking Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/Computer_Vision-YOLOv8-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An advanced computer vision and spatial telemetry pipeline that transforms standard broadcast football footage into a top-down, tactical 2D minimap visualization. This system integrates deep learning object localization, multi-object tracking sequence logic, automated jersey color profiling, and homography state optimization.

---

## Key Features

* **Deep Learning Multi-Object Tracking:** Utilizes fine-tuned YOLOv8 models integrated with ByteTrack to detect and maintain consistent track IDs for players, referees, and the ball, even under severe occlusion during dense match play.
* **Automated Team Profiling:** Features an unsupervised color quantization engine that dynamically segments jersey signatures from frame backgrounds to cluster players into distinct tactical units without manual preset inputs.
* **Homography Spatial Projection:** Employs a robust keypoint detection network to isolate field anchors, mapping camera pixel coordinates to a standard absolute 2D pitch coordinate space (105m × 68m). State matrices are smoothed continuously using an Exponential Moving Average (EMA) algorithm.
* **Statistical Match Telemetry Engine:** Houses a decoupled tracking state machine that logs real-time operational data, calculating cumulative distances covered, dynamic team possession split metrics, and instantaneous player velocities.

---

## 📁 Repository Structure

```text
football-analytics-pipeline/
│
├── data/
│   ├── input.mp4                # Source broadcast video file
│   ├── output.mp4               # Rendered overlay output tactical video
│   └── summary_dashboard.png    # Post-match infographic artifact
│
├── models/
│   ├── best.pt                  # Fine-tuned YOLOv8 weights for element detection
│   └── pose_best.pt             # Pitch keypoint estimation model weights
│
├── stat_engine/
│   └── statistics_engine.py     # Stateful velocity & possession calculator
│
├── team_assignment/
│   └── team_assigner.py         # K-Means jersey color profiling pipeline
│
├── tracking/
│   └── tracker.py               # Inference engine wrapper & ByteTrack state logic
│
├── transformation/
│   └── transformer.py           # Field keypoint homography translation layer
│
├── utils/
│   └── video_utils.py           # Video I/O batch management scripts
│
├── visualization/
│   └── render.py                # 2D tactical field map & dashboard painter
│
├── config.py                    # Static global runtime variables & system paths
└── main.py                      # Core orchestration pipeline entrypoint
```

## 🛠️ Installation & Environment Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/sadaf-mazaheri/football-analytics-pipeline.git](https://github.com/sadaf-mazaheri/football-analytics-pipeline.git)
cd football-analytics-pipeline
```
## 2. Configure Your Environment
Click on your respective operating system below to reveal the customized environment activation and dependency setup steps:


```powershell
# Create a localized virtual environment
python -m venv venv

# Activate the virtual isolation layer
.\venv\Scripts\Activate.ps1

# Upgrade pip and install core system requirements
python -m pip install --upgrade pip
pip install -r requirements.txt
```
```bash
# Create a localized virtual environment
python3 -m venv venv

# Activate the virtual isolation layer
source venv/bin/activate

# Upgrade pip and install core system requirements
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to Run the Project

### 1. Stage Project Assets
Before running the pipeline, prepare your local workspace by creating the data/ and models/ directories and dropping your media and weight assets exactly as shown below:
```text
football-analytics-pipeline/
├── data/
│   └── input.mp4          # Your source broadcast video clip
└── models/
    ├── best.pt            # Fine-tuned YOLOv8 player tracking weights
    └── pose_best.pt       # Pitch keypoint estimation weights
```
### 2. Execute the Inference Pipeline
Once your assets are correctly placed, run the centralized orchestration module from the root directory of your terminal:
```bash
python main.py
```
### 3. View Analytical Artifacts
Once processing wraps up, the system generates two core analytical outputs in your data/ directory:

* data/output.mp4: A modified broadcast output video side-mapped with a moving 2D tactical tracking minimap showing live player movements.

* data/summary_dashboard.png: A publication-grade static infographic highlighting match stats, including individual top speeds, high-intensity walking tracking, total distances covered, and overall team possession percentages.
