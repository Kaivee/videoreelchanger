import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from app.cropper import process_video_pipeline

app = FastAPI(title="OTT-to-Vertical Smart Cropper")

# In-memory progress tracker
progress_store = {}

# Ensure storage directories exist
WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORAGE_DIR = os.path.join(WORKSPACE_DIR, "storage")
UPLOAD_DIR = os.path.join(STORAGE_DIR, "uploads")
PROCESSED_DIR = os.path.join(STORAGE_DIR, "processed")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Ensure static directory exists
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    # Generate unique task ID
    task_id = str(uuid.uuid4())
    
    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".mp4", ".mov", ".avi", ".mkv", ".webm"]:
        raise HTTPException(status_code=400, detail="Invalid video format. Please upload MP4, MOV, AVI, MKV, or WEBM.")
        
    filename = f"{task_id}{ext}"
    input_path = os.path.join(UPLOAD_DIR, filename)
    
    # Save uploaded file
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Initialize track data
    progress_store[task_id] = {
        "percentage": 0.0,
        "status": "Uploaded. Ready to process.",
        "completed": False,
        "error": None,
        "filename": file.filename,
        "input_path": input_path,
        "output_path": os.path.join(PROCESSED_DIR, f"cropped_{task_id}.mp4"),
        "ext": ext
    }
    
    return {"task_id": task_id, "filename": file.filename}

@app.post("/api/process")
async def start_process(
    task_id: str = Form(...),
    smoothness: int = Form(25),
    smoothing_method: str = Form("moving_average"),
    priority: str = Form("Center Face"),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    if task_id not in progress_store:
        raise HTTPException(status_code=404, detail="Task or video not found.")
        
    task_data = progress_store[task_id]
    input_path = task_data["input_path"]
    output_path = task_data["output_path"]
    
    # Run pipeline in a background task
    background_tasks.add_task(
        process_video_pipeline,
        input_path=input_path,
        output_path=output_path,
        smoothness_window=smoothness,
        smoothing_method=smoothing_method,
        priority=priority,
        task_id=task_id,
        progress_store=progress_store
    )
    
    progress_store[task_id]["percentage"] = 1.0
    progress_store[task_id]["status"] = "Processing initialized..."
    
    return {"status": "started", "task_id": task_id}

@app.get("/api/status/{task_id}")
async def get_status(task_id: str):
    if task_id not in progress_store:
        raise HTTPException(status_code=404, detail="Task not found.")
    
    task_data = progress_store[task_id]
    return {
        "percentage": task_data.get("percentage", 0.0),
        "status": task_data.get("status", ""),
        "completed": task_data.get("completed", False),
        "error": task_data.get("error", None)
    }

@app.get("/api/video/original/{task_id}")
async def get_original_video(task_id: str):
    if task_id not in progress_store:
        raise HTTPException(status_code=404, detail="Task not found.")
    
    input_path = progress_store[task_id]["input_path"]
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="Original video file not found.")
        
    return FileResponse(input_path, media_type="video/mp4")

@app.get("/api/video/cropped/{task_id}")
async def get_cropped_video(task_id: str):
    if task_id not in progress_store:
        raise HTTPException(status_code=404, detail="Task not found.")
        
    output_path = progress_store[task_id]["output_path"]
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Cropped video file not found.")
        
    return FileResponse(output_path, media_type="video/mp4")

@app.get("/api/download/{task_id}")
async def download_video(task_id: str):
    if task_id not in progress_store:
        raise HTTPException(status_code=404, detail="Task not found.")
        
    output_path = progress_store[task_id]["output_path"]
    orig_filename = progress_store[task_id]["filename"]
    base_name, _ = os.path.splitext(orig_filename)
    download_filename = f"{base_name}_vertical_9_16.mp4"
    
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Cropped video file not found.")
        
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=download_filename
    )

# Serve static files at root
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
