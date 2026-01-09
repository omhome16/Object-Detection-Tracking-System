"""
FastAPI Backend for Object Detection + Tracking System

Provides REST API and WebSocket endpoints for real-time video processing.
"""

import os
import sys
import cv2
import asyncio
import base64
import json
import re
from datetime import datetime
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import YOLODetector
from src.tracker import DeepSORTTracker
from src.applications import PeopleCounter, VehicleTracker, RetailAnalytics


# Global state
class AppState:
    detector: Optional[YOLODetector] = None
    tracker: Optional[DeepSORTTracker] = None
    app_instance: Optional[Any] = None
    current_mode: str = "people"
    is_processing: bool = False


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models on startup."""
    print("[API] Initializing models...")
    state.detector = YOLODetector(
        model_path="yolov8n.pt",
        confidence_threshold=0.5,
        target_classes=[0]
    )
    state.tracker = DeepSORTTracker()
    state.app_instance = PeopleCounter()
    print("[API] Models loaded")
    yield
    print("[API] Shutting down...")


app = FastAPI(
    title="Object Detection + Tracking API",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request models
class ModeConfig(BaseModel):
    mode: str  # "people", "vehicle", "retail"
    confidence: float = 0.5
    model: str = "yolov8n.pt"


class ProcessingStats(BaseModel):
    mode: str
    stats: Dict[str, Any]
    fps: float
    frame_count: int


# REST Endpoints
@app.get("/")
async def root():
    return {"status": "running", "mode": state.current_mode}


@app.get("/api/status")
async def get_status():
    return {
        "mode": state.current_mode,
        "is_processing": state.is_processing,
        "detector_loaded": state.detector is not None,
        "tracker_loaded": state.tracker is not None
    }


@app.post("/api/config")
async def set_config(config: ModeConfig):
    """Update detection mode and settings."""
    state.current_mode = config.mode
    
    # Update target classes based on mode
    if config.mode == "people":
        target_classes = [0]
        state.app_instance = PeopleCounter()
    elif config.mode == "vehicle":
        target_classes = [2, 3, 5, 7]
        state.app_instance = VehicleTracker()
    elif config.mode == "retail":
        target_classes = [0]
        state.app_instance = RetailAnalytics()
    else:
        raise HTTPException(status_code=400, detail="Invalid mode")
    
    # Reinitialize detector with new settings
    state.detector = YOLODetector(
        model_path=config.model,
        confidence_threshold=config.confidence,
        target_classes=target_classes
    )
    state.tracker = DeepSORTTracker()
    
    return {"status": "ok", "mode": config.mode}


@app.post("/api/reset")
async def reset_stats():
    """Reset tracking and statistics."""
    state.tracker = DeepSORTTracker()
    if state.app_instance:
        state.app_instance.reset()
    return {"status": "ok"}


def draw_simple_tracks(frame: np.ndarray, tracks: List[Dict], class_names: Dict[int, str] = None) -> np.ndarray:
    """Draw bounding boxes and labels on frame - simple and clean."""
    if class_names is None:
        class_names = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
    
    # Color palette
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 128, 0)
    ]
    
    for track in tracks:
        raw_id = track.get("track_id", 0)
        
        # Get numeric ID
        if isinstance(raw_id, str):
            nums = re.findall(r'\d+', str(raw_id))
            track_id = int(nums[0]) if nums else abs(hash(raw_id)) % 100
        else:
            track_id = int(raw_id) if raw_id else 0
        
        bbox = track.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        class_id = track.get("class_id", 0)
        
        # Get color based on track ID
        color = colors[track_id % len(colors)]
        
        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        class_name = class_names.get(class_id, "obj")
        label = f"{track_id}: {class_name}"
        
        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return frame


def process_frame(frame: np.ndarray) -> tuple[np.ndarray, dict]:
    """Process a single frame through detection and tracking."""
    # Detection
    bboxes, confidences, class_ids = state.detector.detect_for_tracker(frame)
    
    # Tracking
    tracks = state.tracker.update(frame, bboxes, confidences, class_ids)
    
    # Start with original frame
    output_frame = frame.copy()
    
    # Draw tracked objects (only once!)
    output_frame = draw_simple_tracks(output_frame, tracks)
    
    # Application processing (stats only, no drawing)
    stats = {}
    if state.current_mode == "people":
        count_in, count_out, current = state.app_instance.update(tracks, frame)
        # Draw counting line only
        h, w = frame.shape[:2]
        cv2.line(output_frame, (0, h//2), (w, h//2), (0, 255, 255), 2)
        cv2.putText(output_frame, f"IN: {count_in}", (10, h//2 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(output_frame, f"OUT: {count_out}", (10, h//2 + 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        stats = {
            "in": count_in,
            "out": count_out,
            "current": current,
            "peak": state.app_instance.stats.peak_count
        }
    elif state.current_mode == "vehicle":
        total, by_type = state.app_instance.update(tracks, frame)
        stats = {
            "total": total,
            "cars": by_type.get("car", 0),
            "trucks": by_type.get("truck", 0),
            "buses": by_type.get("bus", 0),
            "motorcycles": by_type.get("motorcycle", 0)
        }
    elif state.current_mode == "retail":
        metrics = state.app_instance.update(tracks, frame)
        stats = {
            "active": metrics["active_customers"],
            "total": metrics["total_visitors"]
        }
    
    return output_frame, stats


def frame_to_base64(frame: np.ndarray, quality: int = 80) -> str:
    """Encode frame to base64 JPEG."""
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buffer).decode('utf-8')


# WebSocket for real-time video streaming
@app.websocket("/ws/video")
async def video_websocket(websocket: WebSocket):
    """WebSocket endpoint for video streaming."""
    await websocket.accept()
    print("[WS] Client connected")
    
    cap = None
    state.is_processing = False
    
    try:
        while True:
            message = await websocket.receive_text()
            data = json.loads(message)
            
            if data["action"] == "start_webcam":
                # Start webcam capture
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    await websocket.send_json({"error": "Failed to open webcam"})
                    continue
                
                # Set lower resolution for speed
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                
                state.is_processing = True
                frame_count = 0
                start_time = datetime.now()
                skip_frames = 0  # Process every frame
                
                while state.is_processing:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Skip frames for performance (process every 2nd frame)
                    if frame_count % 2 != 0:
                        continue
                    
                    # Process frame
                    output_frame, stats = process_frame(frame)
                    
                    # Calculate FPS
                    elapsed = (datetime.now() - start_time).total_seconds()
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    
                    # Send processed frame (lower quality for speed)
                    await websocket.send_json({
                        "type": "frame",
                        "image": frame_to_base64(output_frame, quality=60),
                        "stats": stats,
                        "fps": round(fps, 1),
                        "frame": frame_count
                    })
                    
                    # Check for stop command (non-blocking)
                    try:
                        msg = await asyncio.wait_for(
                            websocket.receive_text(), 
                            timeout=0.001
                        )
                        if json.loads(msg).get("action") == "stop":
                            state.is_processing = False
                    except asyncio.TimeoutError:
                        pass
                    
                    # Minimal delay
                    await asyncio.sleep(0.01)
                
                if cap:
                    cap.release()
                    cap = None
            
            elif data["action"] == "stop":
                state.is_processing = False
                if cap:
                    cap.release()
                    cap = None
                await websocket.send_json({"type": "stopped"})
            
            elif data["action"] == "set_mode":
                mode = data.get("mode", "people")
                await set_config(ModeConfig(mode=mode))
                await websocket.send_json({"type": "mode_changed", "mode": mode})
    
    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    finally:
        state.is_processing = False
        if cap:
            cap.release()


# Process uploaded video frame by frame
@app.websocket("/ws/upload")
async def upload_websocket(websocket: WebSocket):
    """WebSocket endpoint for processing uploaded video."""
    await websocket.accept()
    print("[WS] Upload client connected")
    
    try:
        while True:
            # Receive frame as base64
            message = await websocket.receive_text()
            data = json.loads(message)
            
            if data["action"] == "frame":
                # Decode frame
                img_data = base64.b64decode(data["image"])
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    # Process
                    output_frame, stats = process_frame(frame)
                    
                    # Send back
                    await websocket.send_json({
                        "type": "processed",
                        "image": frame_to_base64(output_frame),
                        "stats": stats
                    })
            
            elif data["action"] == "set_mode":
                mode = data.get("mode", "people")
                await set_config(ModeConfig(mode=mode))
                await websocket.send_json({"type": "mode_changed", "mode": mode})
    
    except WebSocketDisconnect:
        print("[WS] Upload client disconnected")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
