import base64
import cv2
import numpy as np
import os
import uuid
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from models.predict import RoadAnomalyPredictor

router = APIRouter(prefix="/api/webcam", tags=["webcam"])

# Reuse predictor
predictor = RoadAnomalyPredictor()

# Paths
OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

@router.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time webcam frame processing.
    Now supports recording the webcam stream into an annotated video file on the server.
    """
    await websocket.accept()
    print("Webcam WebSocket connection accepted", flush=True)
    
    # Generate unique session ID for recording
    session_id = str(uuid.uuid4())
    video_filename = f"webcam_session_{session_id}.mp4"
    video_path = os.path.join(OUTPUT_DIR, video_filename)
    
    writer = None
    frame_rate = 10  # matching client's frame sending rate (~10-12 fps)
    
    try:
        while True:
            # Receive data
            data = await websocket.receive_text()
            
            # Check if it is a control message
            try:
                control_msg = json.loads(data)
                if isinstance(control_msg, dict) and control_msg.get("type") == "stop":
                    print(f"Webcam stop request received for session: {session_id}", flush=True)
                    if writer:
                        writer.release()
                        writer = None
                        
                    # Return session completed details
                    await websocket.send_json({
                        "success": True,
                        "session_completed": True,
                        "video_url": f"/static/outputs/{video_filename}"
                    })
                    break
            except Exception:
                # Catch all parse errors and fallback to frame processing
                pass
                
            # Parse base64 frame
            if "," in data:
                header, encoded = data.split(",", 1)
            else:
                encoded = data
                
            # Decode base64 to bytes
            try:
                img_bytes = base64.b64decode(encoded)
            except Exception as e:
                print(f"Failed to decode base64: {e}", flush=True)
                continue
                
            # Convert bytes to cv2 image
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                print("Decoded frame is None!", flush=True)
                continue
                
            # Run inference
            results = predictor.model(frame, verbose=False)
            result = results[0]
            
            # Parse detections
            detections = []
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()
                
                cls_name = predictor.class_names.get(cls_id, f"Class {cls_id}")
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 2),
                    "bbox": [round(coord, 2) for coord in xyxy]
                })
                
            # Draw overlay
            annotated_frame = result.plot(line_width=2, font_size=12)
            
            # Initialize VideoWriter on first valid frame
            if writer is None:
                height, width, _ = annotated_frame.shape
                print(f"Initializing VideoWriter at: {video_path} ({width}x{height})", flush=True)
                codecs = ['avc1', 'mp4v']
                for codec in codecs:
                    try:
                        fourcc = cv2.VideoWriter_fourcc(*codec)
                        writer = cv2.VideoWriter(video_path, fourcc, frame_rate, (width, height))
                        if writer.isOpened():
                            print(f"Started webcam recording using codec: {codec}", flush=True)
                            break
                        else:
                            print(f"VideoWriter did not open with codec: {codec}", flush=True)
                    except Exception as e:
                        print(f"Failed to open VideoWriter with {codec}: {e}", flush=True)
                
                if writer is None or not writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(video_path, fourcc, frame_rate, (width, height))
                    print("Started webcam recording using fallback codec: mp4v", flush=True)
            
            # Record annotated frame
            if writer and writer.isOpened():
                writer.write(annotated_frame)
                
            # Encode back to JPEG
            _, buffer = cv2.imencode('.jpg', annotated_frame)
            processed_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send back annotated frame
            await websocket.send_json({
                "success": True,
                "session_completed": False,
                "image": f"data:image/jpeg;base64,{processed_base64}",
                "detections": detections,
                "total_detections": len(detections)
            })
            
    except WebSocketDisconnect:
        print(f"Webcam WebSocket disconnected for session: {session_id}", flush=True)
    except Exception as e:
        print(f"Error in webcam stream WebSocket: {e}", flush=True)
    finally:
        # Clean release
        if writer:
            writer.release()
            print(f"Released webcam VideoWriter for session: {session_id}")
