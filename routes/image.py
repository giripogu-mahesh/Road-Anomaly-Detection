import os
import shutil
import uuid
import json
from datetime import datetime
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from models.predict import RoadAnomalyPredictor

router = APIRouter(prefix="/api/image", tags=["image"])

# Instantiate the predictor
predictor = RoadAnomalyPredictor()

# Paths
UPLOAD_DIR = "static/uploads"
OUTPUT_DIR = "static/outputs"
SAMPLE_DIR = "sample_test_30"

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_prediction_details(unique_filename: str, detections: list, class_counts: dict, total_detections: int) -> str:
    """
    Saves prediction details to an individual JSON file and appends to a central log.
    Returns the relative path to the saved JSON file.
    """
    base_name = os.path.splitext(unique_filename)[0]
    log_filename = f"{base_name}_results.json"
    log_path = os.path.join(OUTPUT_DIR, log_filename)
    
    log_data = {
        "filename": unique_filename,
        "timestamp": datetime.now().isoformat(),
        "total_detections": total_detections,
        "class_counts": class_counts,
        "detections": detections
    }
    
    # Save individual log
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=4)
        
    # Append to central log
    history_path = os.path.join(OUTPUT_DIR, "detection_history.json")
    history = []
    if os.path.exists(history_path):
        try:
            with open(history_path, "r") as f:
                history = json.load(f)
        except Exception:
            history = []
            
    history.append(log_data)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=4)
        
    return f"/static/outputs/{log_filename}"

@router.post("/predict")
async def predict_uploaded_image(file: UploadFile = File(...)):
    """
    Endpoint to receive an uploaded image, run predictions using YOLOv11,
    save the annotated result, log details to a JSON file, and return results.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
        
    # Generate unique filename to avoid caching issues
    ext = os.path.splitext(file.filename)[1]
    unique_filename = f"{uuid.uuid4()}{ext}"
    input_path = os.path.join(UPLOAD_DIR, unique_filename)
    
    # Save the file
    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded image: {str(e)}")
        
    # Predict
    try:
        results = predictor.predict_image(input_path, OUTPUT_DIR)
        
        # Save details to file
        log_url = save_prediction_details(
            unique_filename=unique_filename,
            detections=results["detections"],
            class_counts=results["class_counts"],
            total_detections=results["total_detections"]
        )
        
        # Build URLs
        original_url = f"/static/uploads/{unique_filename}"
        annotated_url = f"/static/outputs/{unique_filename}"
        
        return JSONResponse(content={
            "success": True,
            "original_url": original_url,
            "annotated_url": annotated_url,
            "log_url": log_url,
            "detections": results["detections"],
            "class_counts": results["class_counts"],
            "total_detections": results["total_detections"]
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@router.get("/samples")
async def get_sample_images():
    """
    Endpoint to list all sample images available for testing.
    """
    if not os.path.exists(SAMPLE_DIR):
        return JSONResponse(content={"samples": []})
        
    samples = [
        f for f in os.listdir(SAMPLE_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return JSONResponse(content={"samples": sorted(samples)})

@router.post("/predict-sample/{filename}")
async def predict_sample_image(filename: str):
    """
    Endpoint to run predictions on a selected sample image.
    """
    sample_path = os.path.join(SAMPLE_DIR, filename)
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample image not found.")
        
    # Generate a unique filename and copy it to uploads directory
    ext = os.path.splitext(filename)[1]
    unique_filename = f"{uuid.uuid4()}{ext}"
    input_path = os.path.join(UPLOAD_DIR, unique_filename)
    
    try:
        shutil.copy(sample_path, input_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to copy sample image: {str(e)}")
        
    # Predict
    try:
        results = predictor.predict_image(input_path, OUTPUT_DIR)
        
        # Save details to file
        log_url = save_prediction_details(
            unique_filename=unique_filename,
            detections=results["detections"],
            class_counts=results["class_counts"],
            total_detections=results["total_detections"]
        )
        
        # Build URLs
        original_url = f"/static/uploads/{unique_filename}"
        annotated_url = f"/static/outputs/{unique_filename}"
        
        return JSONResponse(content={
            "success": True,
            "original_url": original_url,
            "annotated_url": annotated_url,
            "log_url": log_url,
            "detections": results["detections"],
            "class_counts": results["class_counts"],
            "total_detections": results["total_detections"]
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
