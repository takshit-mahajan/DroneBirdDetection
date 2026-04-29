# 🚁 Real-Time Drone Intrusion Detection and Bird Differentiation

> An intelligent edge AI surveillance system that detects and classifies aerial objects (birds vs drones) in real time using deep learning, deployed on NVIDIA Jetson Nano.


**Author:** Takshit Mahajan | **Guide:** Mr. Manav Malhotra

---

## 📌 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Models Trained](#models-trained)
- [Performance Metrics](#performance-metrics)
- [Tech Stack](#tech-stack)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Use Cases](#use-cases)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [References](#references)

---

## 🔍 Overview

The rapid proliferation of drones has introduced serious security and privacy challenges in campuses, industrial zones, warehouses, farms, and restricted locations. Conventional surveillance systems fail to distinguish drones from birds, causing frequent false alarms.

This project presents a **low-cost, edge-based real-time aerial surveillance system** that:
- Detects flying objects using a live camera feed
- Accurately classifies them as **Bird** or **Drone**
- Triggers **instant alerts** (beep + dashboard notification) on drone detection
- Runs entirely on **NVIDIA Jetson Nano** — no cloud dependency

---

## ✨ Features

- 🎥 **Live camera feed** with real-time bounding boxes and confidence scores
- 🚨 **Instant alert system** — audible beep + dashboard status change on drone detection
- 📸 **Automatic snapshot capture** with timestamps for evidence logging
- 📋 **CSV-based detection logging** (date, time, label, snapshot path)
- 🦅 **Bird/Drone differentiation** to minimize false alarms
- 🖥️ **Interactive web dashboard** built with Flask, OpenCV, HTML/CSS/JS
- ⚡ **Edge computing** — all inference runs locally on Jetson Nano (low latency, privacy-first)
- 🔢 **Unique drone event counter** to avoid repeated counting of the same detection

---

## 📁 Project Structure

```
project-root/                
│
├── data_quality_checks/         # Dataset preprocessing and validation scripts
│   ├── count.py                 # Image & label count verification
│   ├── duplicates_check.py      # Hash-based duplicate image detection
│   ├── empty_label.py           # Empty annotation file detection
│   └── missing_labels.py        # Missing label verification
│
├── dataset/                     # Custom Bird vs Drone dataset
│   ├── train/                   # Training set (~70%)
│   ├── valid/                   # Validation set (~20%)
│   ├── test/                    # Test set (~10%)
│   └── data.yaml                # Dataset configuration (class names & paths)
│
├── Final_flow/                  # Final deployment pipeline
│   ├── backend/                 # Flask server & detection logic
│   └── frontend/                # Dashboard UI (HTML/CSS/JS)
│
├── testing/                     # Model inference & testing scripts
│   ├── yolov8m/
│   ├── yolov8n/
│   └── yolov8s/
│
└── training/                    # Model training scripts
    ├── faster_rcnn/
    ├── yolov8m_train/
    ├── yolov8n_train/
    └── yolov8s_train/
```

---

## 🏗️ System Architecture

```
Custom Dataset (Bird + Drone Images)
        ↓
Data Preprocessing & Quality Checks
        ↓
Data Augmentation (flip, scale, rotate, brightness)
        ↓
Model Training (GPU — RTX 4050)
  ├── YOLOv8n  ├── YOLOv8s  ├── YOLOv8m  └── Faster R-CNN
        ↓
Best Model Selected → best.pt
        ↓
Deploy on NVIDIA Jetson Nano (Edge AI)
        ↓
Live USB Camera Feed
        ↓
Real-Time Detection (bounding box + label + confidence)
        ↓
    ┌───────────────────────────────────────────────────────┐
    │  Drone? → ALERT (beep + dashboard update + snapshot)  │
    │  Bird?  → Display only (no alert)                     │
    └───────────────────────────────────────────────────────┘
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Name** | Custom Bird vs Drone Detection |
| **Total Images** | 7,737 |
| **Classes** | 2 — `Bird` (0), `Drone` (1) |
| **Annotation Format** | YOLO format (bounding boxes) |
| **Split** | Train 70% / Validation 20% / Test 10% |
| **Sources** | Public datasets + 3 manually added images |
| **Variations** | Backgrounds, lighting, object sizes, angles, partial visibility |

### Data Quality Checks Performed
- Image & label count verification
- Hash-based duplicate detection & removal
- Missing label verification
- Empty annotation detection
- Bounding box format & class ID validation

---

## 🤖 Models Trained

| Model | Architecture | Framework | Notes |
|---|---|---|---|
| **YOLOv8n** | Nano — lightweight one-stage detector | PyTorch + Ultralytics | ✅ Final deployment model |
| **YOLOv8s** | Small — deeper layers, higher accuracy | PyTorch + Ultralytics | Best raw speed on local GPU |
| **YOLOv8m** | Medium — larger backbone, more parameters | PyTorch + Ultralytics | Highest accuracy potential |
| **Faster R-CNN** | Two-stage RPN + classifier | PyTorch + Torchvision | slowest |

All YOLO models use **640×640 RGB input** → Bounding boxes + class labels + confidence scores as output.

**Final model selected: YOLOv8n** — best balance of speed, lightweight size, and edge deployment compatibility.

---

## ⚡ Performance Metrics

> Measured on local GPU system, averaged over ~100 frames of live camera feed.

| Model | Avg Latency | Avg FPS |
|---|---|---|
| YOLOv8n | 8.33 ms | 120.12 |
| YOLOv8s | 7.80 ms | 125.4 |
| YOLOv8m | 12.02 ms | 83.23 |

> Note: Jetson Nano FPS will be lower than local GPU measurements due to hardware constraints.

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|---|---|
| **Deep Learning** | Ultralytics YOLOv8, PyTorch, Torchvision |
| **Computer Vision** | OpenCV |
| **Web Dashboard** | Python Flask, HTML, CSS, JavaScript |
| **Image Processing** | PIL (Pillow) |
| **Data Handling** | CSV, OS, Datetime |
| **Edge Hardware** | NVIDIA Jetson Nano (JetPack OS) |
| **Training Hardware** | RTX 4050 GPU |
| **IDE** | Visual Studio Code |

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/drone-intrusion-detection.git
cd drone-intrusion-detection
```

### 2. Install Dependencies
```bash
pip install ultralytics opencv-python flask pillow torch torchvision
```

### 3. Prepare the Dataset
Place your dataset in the `dataset/` folder following the structure:
```
dataset/
  train/images/  train/labels/
  valid/images/  valid/labels/
  test/images/   test/labels/
  data.yaml
```

### 4. Run Data Quality Checks
```bash
python data_quality_checks/count.py
python data_quality_checks/duplicates_check.py
python data_quality_checks/missing_labels.py
python data_quality_checks/empty_label.py
```

### 5. Train a Model
```bash
cd training/yolov8n_train
python train.py   # or follow the training notebook/script inside
```

### 6. Run the Dashboard (Local)
```bash
cd Final_flow/backend
python app.py
```
Then open `http://localhost:5000` in your browser.

### 7. Deploy on Jetson Nano
- Transfer `best.pt` and project files to Jetson Nano
- Install JetPack, OpenCV, PyTorch (Jetson-compatible builds)
- Connect USB webcam
- Run `python app.py` on the device

---

## 🖥️ Usage

1. Start the Flask server.
2. Open the dashboard in a browser.
3. The live camera feed begins processing frames automatically.
4. **Drone detected** → Red ALERT status, beep sound, snapshot saved, event logged to CSV.
5. **Bird detected** → Displayed with bounding box only, no alert triggered.

---

## 🏭 Use Cases

- 🏫 Educational campuses
- 🏭 Industrial plants & warehouses
- 🌾 Farms & agricultural zones
- ✈️ Airport perimeters
- 🎪 Public events & gatherings
- 🏛️ Government & military restricted zones
- 🏙️ Smart city perimeter monitoring

---

## ⚠️ Limitations

- Accuracy may reduce in low-light, foggy, or rainy conditions
- Very small or distant drones may be missed
- Fast-moving drones can cause motion blur and missed detections
- Partially occluded objects (trees, buildings) may not be recognized
- Visually similar objects (kites, large birds) may occasionally cause false positives
- Jetson Nano hardware limits FPS for heavier models
- Detection is limited to trained classes only (Bird, Drone)

---

## 🚀 Future Scope

- [ ] TensorRT optimization & model quantization for faster Jetson Nano inference
- [ ] Multi-camera support for wider area coverage
- [ ] Object tracking across frames
- [ ] Infrared / thermal camera support for night detection
- [ ] GPS tagging and geofencing for location-based alerts
- [ ] Mobile / SMS / email alert integration
- [ ] Cloud connectivity for remote monitoring & centralized storage
- [ ] Advanced analytics dashboard with detection heatmaps and trends
- [ ] Extended class support (helicopters, unknown aerial objects)

---

## 📚 References

1. Redmon, J. et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection*. CVPR.
2. Bochkovskiy, A. et al. (2020). *YOLOv4: Optimal Speed and Accuracy of Object Detection*. arXiv:2004.10934.
3. Jocher, G. et al. (2023). *Ultralytics YOLOv8 Documentation*. Ultralytics Inc.
4. Kim, S. et al. (2022). *Real-Time UAV Detection and Classification Using Deep Learning Based Vision Systems*. IJCVA, 14(3), 112–121.
5. Sharma, R. et al. (2021). *Bird and Drone Differentiation in Surveillance Systems Using CNNs*. JAIES, 8(2), 45–53.

---

## 👤 Author

**Takshit Mahajan**  
Department of Computer Science and Engineering  
Thapar Institute of Engineering & Technology, Patiala — 147004  
Under the guidance of **Mr. Manav Malhotra**

---

