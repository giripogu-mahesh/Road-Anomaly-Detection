# RoadGuard AI - Road Anomaly Detection Dashboard

RoadGuard AI is a deep learning-based Road Anomaly Detection web application powered by **FastAPI** and **YOLOv11**. It detects road cracks (longitudinal, transverse, alligator), potholes, and other corruptions from images, videos, and live webcam feeds.

---

## 🌟 Key Features

1. **Model Performance Analytics (Dashboard)**: View metrics from model training, including normalized confusion matrices and training progression logs.
2. **Interactive Image Detection**: Upload your own image or choose from a gallery of 30 test samples. Slide to compare original versus YOLO-detected road anomalies in real-time.
3. **Video Processing Queue**: Upload road inspection video clips, monitor real-time frame progress via Server-Sent Events (SSE), and download or preview annotated video output.
4. **Live Webcam Scanning**: Conduct live scans over WebSockets. Frames are captured, encoded, processed on the backend, and returned with overlays at a fast frame-rate.
5. **Categorized Anomalies**:
   * `0`: Longitudinal Crack
   * `1`: Transverse Crack
   * `2`: Alligator Crack
   * `3`: Other Corruption
   * `4`: Pothole

---

## 🛠️ Project Structure

```text
Road_Anomaly/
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
│   │   └── style.css          # Premium Dark-themed styling
│   ├── js/
│   │   └── app.js             # UI controls, WebSockets & SSE client
│   ├── uploads/               # Saved original uploads (temporary)
│   └── outputs/               # Saved annotated outputs (images/videos)
└── templates/
    └── index.html             # Main Dashboard template
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed. It is highly recommended to run this project inside a virtual environment.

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

## 🔧 Model Optimization (Optional)

To improve detection capabilities, you can:
* **Train longer**: Run more epochs on the RDD2022 dataset.
* **Increase model size**: Upgrade from `yolo11n.pt` (Nano) to `yolo11s.pt` (Small) or `yolo11m.pt` (Medium).
* **Augment images**: Add random flips, blurs, and contrast adjusters during training configurations.
