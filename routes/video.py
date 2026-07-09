import os
import uuid
import json
import asyncio
from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from models.predict import RoadAnomalyPredictor

router = APIRouter(prefix="/api/video", tags=["video"])

# Reuse predictor
predictor = RoadAnomalyPredictor()

# Paths
UPLOAD_DIR = "static/uploads"
OUTPUT_DIR = "static/outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# In-memory store for tracking task status
video_tasks = {}

def process_video_task(task_id: str, input_path: str, output_path: str, filename: str):
    """
    Background job that processes the video using the predictor
    and updates progress. Runs in a separate thread via FastAPI BackgroundTasks.
    """
    try:
        video_tasks[task_id] = {
            "status": "processing",
            "progress": 0.0,
            "filename": filename,
            "error": None
        }
        
        def progress_callback(percent):
            video_tasks[task_id]["progress"] = percent
            
        result = predictor.predict_video(
            video_path=input_path,
            save_path=output_path,
            progress_callback=progress_callback
        )
        
        video_tasks[task_id].update({
            "status": "completed",
            "progress": 100.0,
            "result": result,
            "video_url": f"/static/outputs/{filename}"
        })
        
    except Exception as e:
        print(f"Error processing video task {task_id}: {e}")
        video_tasks[task_id].update({
            "status": "failed",
            "error": str(e),
            "progress": 0.0
        })

@router.post("/predict")
async def predict_uploaded_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Endpoint to receive an uploaded video, start a background inference task,
    and return a task ID.
    """
    if not file.content_type.startswith("video/"):
        # Some browsers might send octet-stream for video files, check extension too
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
            raise HTTPException(status_code=400, detail="Uploaded file is not a supported video.")
            
    # Generate unique filename
    ext = os.path.splitext(file.filename)[1]
    if not ext:
        ext = ".mp4"
    unique_filename = f"{uuid.uuid4()}{ext}"
    input_path = os.path.join(UPLOAD_DIR, unique_filename)
    output_path = os.path.join(OUTPUT_DIR, unique_filename)
    
    # Save upload
    try:
        with open(input_path, "wb") as buffer:
            shutil_data = file.file.read()
            buffer.write(shutil_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded video: {str(e)}")
        
    # Generate task ID
    task_id = str(uuid.uuid4())
    
    # Add to background tasks
    background_tasks.add_task(
        process_video_task,
        task_id=task_id,
        input_path=input_path,
        output_path=output_path,
        filename=unique_filename
    )
    
    return JSONResponse(content={
        "success": True,
        "task_id": task_id,
        "filename": file.filename,
        "message": "Video processing started in the background."
    })

@router.get("/progress/{task_id}")
async def get_video_progress(task_id: str):
    """
    Server-Sent Events (SSE) endpoint to stream video processing progress in real-time.
    """
    if task_id not in video_tasks:
        raise HTTPException(status_code=404, detail="Video task not found.")
        
    async def event_generator():
        while True:
            task = video_tasks.get(task_id)
            if not task:
                yield f"data: {json.dumps({'status': 'not_found'})}\n\n"
                break
                
            yield f"data: {json.dumps(task)}\n\n"
            
            if task["status"] in ["completed", "failed"]:
                break
                
            await asyncio.sleep(0.5)
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@router.get("/status/{task_id}")
async def get_video_status(task_id: str):
    """
    Standard GET endpoint to check status of video processing.
    """
    if task_id not in video_tasks:
        raise HTTPException(status_code=404, detail="Video task not found.")
    return JSONResponse(content=video_tasks[task_id])
