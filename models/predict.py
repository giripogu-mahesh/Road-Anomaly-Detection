import os
import cv2
import time
from pathlib import Path
from ultralytics import YOLO

class RoadAnomalyPredictor:
    def __init__(self, model_path: str = None):
        if model_path is None:
            # Look in the standard training output directory first
            best_model_path = Path("runs/detect/runs/yolo11n_100epochs/weights/best.pt")
            if best_model_path.exists():
                model_path = str(best_model_path)
            else:
                # Fallback to root model files if they exist
                if Path("yolo11n.pt").exists():
                    model_path = "yolo11n.pt"
                else:
                    model_path = "yolo11n.pt"  # Will download automatically if not found
        
        print(f"Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        
        # Explicit class mappings based on dataset configuration
        self.class_names = {
            0: "Longitudinal Crack",
            1: "Transverse Crack",
            2: "Alligator Crack",
            3: "Other Corruption",
            4: "Pothole"
        }

    def predict_image(self, image_path: str, save_dir: str) -> dict:
        """
        Runs prediction on a single image, saves the annotated image to save_dir,
        and returns details of the detections.
        """
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.basename(image_path)
        output_path = os.path.join(save_dir, filename)
        
        # Run inference
        results = self.model(image_path)
        result = results[0]
        
        # Count classes
        class_counts = {name: 0 for name in self.class_names.values()}
        detections = []
        
        # Parse boxes
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            
            # Map class id to name
            cls_name = self.class_names.get(cls_id, f"Class {cls_id}")
            if cls_name in class_counts:
                class_counts[cls_name] += 1
            else:
                class_counts[cls_name] = 1
                
            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": conf,
                "bbox": [round(coord, 2) for coord in xyxy]
            })
            
        # Draw and save annotated image
        # Plot uses high quality rendering
        annotated_img = result.plot(line_width=2, font_size=12)
        cv2.imwrite(output_path, annotated_img)
        
        return {
            "filename": filename,
            "detections": detections,
            "class_counts": class_counts,
            "total_detections": len(detections),
            "output_path": output_path
        }

    def predict_video(self, video_path: str, save_path: str, progress_callback=None) -> dict:
        """
        Processes a video frame by frame, runs predictions, overlays bounding boxes,
        saves the processed video, and invokes progress_callback(progress_percentage).
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps == 0 or total_frames == 0:
            # Fallback if properties can't be read
            fps = 30
            total_frames = 100
            
        # Try to use standard codecs compatible with HTML5.
        # avc1 is H.264 which is widely supported in browsers but might require plugins on server.
        # mp4v is highly reliable as fallback.
        codecs = ['avc1', 'mp4v', 'XVID']
        writer = None
        
        for codec in codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
                # Check if it was successfully initialized
                if writer.isOpened():
                    print(f"Initialized VideoWriter with codec: {codec}")
                    break
            except Exception as e:
                print(f"Failed to initialize VideoWriter with codec {codec}: {e}")
                
        if writer is None or not writer.isOpened():
            # Absolute fallback
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
            
        frame_idx = 0
        total_detections_count = 0
        class_counts = {name: 0 for name in self.class_names.values()}
        
        start_time = time.time()
        
        # To avoid overloading, we can optionally skip frames, but let's process all frames
        # and provide progress updates.
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            
            # Predict on single frame (stream=True is memory efficient)
            results = self.model(frame, verbose=False)
            result = results[0]
            
            # Count boxes
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                cls_name = self.class_names.get(cls_id, f"Class {cls_id}")
                if cls_name in class_counts:
                    class_counts[cls_name] += 1
                total_detections_count += 1
                
            # Plot bounding boxes
            annotated_frame = result.plot(line_width=2, font_size=12)
            writer.write(annotated_frame)
            
            if progress_callback and total_frames > 0:
                progress = (frame_idx / total_frames) * 100
                progress_callback(round(progress, 1))
                
        cap.release()
        writer.release()
        
        duration = time.time() - start_time
        
        return {
            "total_frames": total_frames,
            "processed_frames": frame_idx,
            "total_detections": total_detections_count,
            "class_counts": class_counts,
            "processing_time_sec": round(duration, 2),
            "fps_processed": round(frame_idx / duration, 2) if duration > 0 else 0
        }
