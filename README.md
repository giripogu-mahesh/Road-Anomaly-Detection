# RoadGuard AI | Road damage detection

Inspect a photo, upload a video or stream webcam frames through a FastAPI dashboard. The [dataset configuration](data.yaml) defines five classes: longitudinal crack, transverse crack, alligator crack, other corruption and pothole.

## Validation results

[YOLO11n training log](runs/detect/runs/yolo11n_100epochs/results.csv) · Epoch 100 · Bounding boxes

| Precision | Recall | mAP@50 | mAP@50–95 |
| ---: | ---: | ---: | ---: |
| 63.45% | 54.69% | 58.98% | 31.96% |

These figures describe the final validation row. The saved best checkpoint may come from a different epoch. No held-out test score is inferred here.

[Precision–recall curve](runs/detect/runs/yolo11n_100epochs/BoxPR_curve.png) · [Confusion matrix](runs/detect/runs/yolo11n_100epochs/confusion_matrix.png)

## Check the checkpoint first

The [predictor](models/predict.py) looks for `runs/detect/runs/yolo11n_100epochs/weights/best.pt` relative to the working directory. If the file is missing, it falls back to generic `yolo11n.pt` weights. Those class IDs do not correspond to the dashboard’s five road damage labels.

Start the server from the repository root. Check the **Loading YOLO model from** message before interpreting results. If it shows the fallback, restore the trained checkpoint first.

## Input modes

| Input | Processing | Where to look |
| --- | --- | --- |
| Image | Run detection on one upload and inspect the annotated output | [Image route](routes/image.py) |
| Video | Return a task ID and stream progress through Server-Sent Events | [Video route](routes/video.py) |
| Webcam | Exchange live frames over a WebSocket | [Webcam route](routes/webcam.py) |

Try one of the [sample images](sample_test_30/) first. Compare the boxes with the original image and look for missed cracks and false detections before moving to video.

## Project Structure

```text
Road-Anomaly-Detection/
├── app.py                     # Main FastAPI Entrypoint
├── data.yaml                  # YOLO Dataset Configurations
├── sample_test_30/            # Gallery of 30 Test Images
├── requirements.txt           # Python Dependencies
├── models/
│   └── predict.py             # Inference wrappers for Image/Video
├── routes/
│   ├── image.py               # Image processing endpoints
│   ├── video.py               # Video background task endpoints
│   └── webcam.py              # WebSocket webcam streaming endpoint
├── static/
│   ├── css/
│   │   └── style.css          # Dashboard styles
│   ├── js/
│   │   └── app.js             # UI controls, WebSockets & SSE client
│   ├── uploads/               # Saved original uploads (temporary)
│   └── outputs/               # Saved annotated outputs (images/videos)
└── templates/
    └── index.html             # Main Dashboard template
```

---

## Getting Started

### 1. Prerequisites
Use a Python virtual environment compatible with the packages in [requirements.txt](requirements.txt).

### 2. Install Dependencies
Activate your virtual environment and install the required libraries:
```bash
pip install -r requirements.txt
```

### 3. Run the Server
Launch the FastAPI development server:
```bash
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

### 4. Access the Dashboard
Open your browser and navigate to:
[http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## Model Optimization (Optional)

To improve detection capabilities, you can:
* **Train longer**: Run more epochs on the RDD2022 dataset.
* **Increase model size**: Upgrade from `yolo11n.pt` (Nano) to `yolo11s.pt` (Small) or `yolo11m.pt` (Medium).
* **Augment images**: Add random flips, blurs, and contrast adjusters during training configurations.
