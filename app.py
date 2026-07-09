from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from routes.image import router as image_router
from routes.video import router as video_router
from routes.webcam import router as webcam_router

app = FastAPI(
    title="Road Anomaly Detection",
    description="Deep learning-based road crack and pothole detection dashboard using YOLOv11."
)

# CORS middleware config (optional but good practice)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static Files
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/sample_test_30", StaticFiles(directory="sample_test_30"), name="sample_test_30")
app.mount("/runs", StaticFiles(directory="runs"), name="runs")

# HTML Templates
templates = Jinja2Templates(directory="templates")

# Include Routers
app.include_router(image_router)
app.include_router(video_router)
app.include_router(webcam_router)
@app.get("/")
def home(request: Request):
    """
    Renders the main dashboard HTML interface.
    """
    return templates.TemplateResponse(request=request, name="index.html")