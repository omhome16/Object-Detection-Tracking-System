"""
Utility Functions for Object Detection + Tracking System

Common utilities for configuration loading, visualization, and metrics.
"""

import os
import cv2
import yaml
import time
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from collections import deque


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Configuration dictionary
    """
    if not os.path.exists(config_path):
        print(f"[Warning] Config file not found: {config_path}")
        print("[Warning] Using default configuration")
        return get_default_config()
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"[Config] Loaded configuration from {config_path}")
    return config


def get_default_config() -> Dict[str, Any]:
    """Get default configuration."""
    return {
        "detector": {
            "model": "yolov8n.pt",
            "confidence_threshold": 0.5,
            "iou_threshold": 0.45,
            "device": "auto",
            "target_classes": {"people": [0], "vehicles": [2, 3, 5, 7], "all": None}
        },
        "tracker": {
            "max_age": 30,
            "n_init": 3,
            "max_iou_distance": 0.7,
            "max_cosine_distance": 0.3,
            "nn_budget": 100,
            "embedder": "mobilenet"
        },
        "output": {
            "save_video": True,
            "save_csv": True,
            "output_dir": "output",
            "show_fps": True,
            "show_count": True,
            "show_tracks": True,
            "track_trail_length": 30
        },
        "colors": {
            "person": [0, 255, 0],
            "car": [255, 0, 0],
            "truck": [0, 0, 255],
            "bus": [255, 255, 0],
            "motorcycle": [0, 255, 255],
            "default": [255, 255, 255]
        }
    }


# Color palette for track IDs
TRACK_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 128, 0),
    (0, 128, 255), (128, 255, 0), (255, 0, 128), (0, 255, 128),
    (128, 128, 255), (255, 128, 128), (128, 255, 128), (255, 255, 128)
]


def get_color_for_track(track_id) -> Tuple[int, int, int]:
    """Get a consistent color for a track ID."""
    # Handle string track_ids by hashing
    if isinstance(track_id, str):
        track_id = hash(track_id)
    track_id = int(track_id)
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


def draw_tracks(
    frame: np.ndarray,
    tracks: List[Dict[str, Any]],
    track_histories: Dict[int, List[Tuple[int, int]]],
    class_names: Dict[int, str] = None,
    show_trails: bool = True,
    trail_length: int = 30,
    show_id: bool = True,
    show_class: bool = True
) -> np.ndarray:
    """
    Draw tracked objects on frame with optional trails.
    """
    annotated = frame.copy()
    
    if class_names is None:
        class_names = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
    
    for track in tracks:
        raw_track_id = track["track_id"]
        x1, y1, x2, y2 = track["bbox"]
        class_id = track.get("class_id", 0)
        
        # Extract numeric ID from track_id (handle string IDs)
        if isinstance(raw_track_id, str):
            # Try to extract just numbers
            import re
            nums = re.findall(r'\d+', str(raw_track_id))
            display_id = int(nums[0]) if nums else abs(hash(raw_track_id)) % 1000
        else:
            display_id = int(raw_track_id)
        
        # Get color for this track
        color = get_color_for_track(display_id)
        
        # Draw bounding box with thicker lines
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Prepare simple label
        class_name = class_names.get(class_id, "obj")
        label = f"{display_id}: {class_name}"
        
        # Draw label background
        font_scale = 0.5
        thickness = 1
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        # Position label above box
        label_y = max(y1 - 5, label_h + 5)
        
        cv2.rectangle(
            annotated, 
            (x1, label_y - label_h - 4), 
            (x1 + label_w + 4, label_y + 2), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated, label, (x1 + 2, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness
        )
        
        # Draw trail (simplified)
        if show_trails:
            # Use display_id or raw_track_id for history lookup
            history_key = raw_track_id
            if history_key in track_histories:
                history = track_histories[history_key][-trail_length:]
                if len(history) > 1:
                    pts = np.array(history, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(annotated, [pts], False, color, 2)
    
    return annotated


def draw_counting_line(
    frame: np.ndarray,
    line_start: Tuple[float, float],
    line_end: Tuple[float, float],
    count_in: int = 0,
    count_out: int = 0,
    color: Tuple[int, int, int] = (0, 255, 255)
) -> np.ndarray:
    """
    Draw a counting line on the frame.
    
    Args:
        frame: Input frame
        line_start: Normalized start point (0-1)
        line_end: Normalized end point (0-1)
        count_in: Count of objects entering
        count_out: Count of objects exiting
        color: Line color (BGR)
        
    Returns:
        Annotated frame
    """
    h, w = frame.shape[:2]
    
    # Convert normalized coordinates to pixel coordinates
    pt1 = (int(line_start[0] * w), int(line_start[1] * h))
    pt2 = (int(line_end[0] * w), int(line_end[1] * h))
    
    # Draw line
    cv2.line(frame, pt1, pt2, color, 3)
    
    # Draw count labels
    mid_x = (pt1[0] + pt2[0]) // 2
    mid_y = (pt1[1] + pt2[1]) // 2
    
    cv2.putText(frame, f"IN: {count_in}", (mid_x - 80, mid_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {count_out}", (mid_x - 80, mid_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    return frame


def draw_roi(
    frame: np.ndarray,
    roi_points: List[List[float]],
    color: Tuple[int, int, int] = (255, 0, 255),
    alpha: float = 0.3
) -> np.ndarray:
    """
    Draw a region of interest on the frame.
    
    Args:
        frame: Input frame
        roi_points: List of normalized [x, y] points defining the ROI
        color: ROI color (BGR)
        alpha: Transparency for fill
        
    Returns:
        Annotated frame
    """
    h, w = frame.shape[:2]
    
    # Convert normalized coordinates to pixel coordinates
    pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in roi_points], np.int32)
    pts = pts.reshape((-1, 1, 2))
    
    # Create overlay for semi-transparent fill
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Draw border
    cv2.polylines(frame, [pts], True, color, 2)
    
    return frame


class FPSCounter:
    """Calculate and display FPS."""
    
    def __init__(self, avg_frames: int = 30):
        """
        Initialize FPS counter.
        
        Args:
            avg_frames: Number of frames to average over
        """
        self.frame_times = deque(maxlen=avg_frames)
        self.last_time = time.time()
    
    def update(self) -> float:
        """
        Update FPS counter.
        
        Returns:
            Current FPS
        """
        current_time = time.time()
        self.frame_times.append(current_time - self.last_time)
        self.last_time = current_time
        
        if len(self.frame_times) > 0:
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
        return 0.0
    
    def draw(self, frame: np.ndarray, position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """Draw FPS on frame."""
        fps = self.update()
        cv2.putText(frame, f"FPS: {fps:.1f}", position,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return frame


def calculate_fps(frame_times: List[float]) -> float:
    """
    Calculate FPS from frame times.
    
    Args:
        frame_times: List of frame processing times
        
    Returns:
        Average FPS
    """
    if len(frame_times) == 0:
        return 0.0
    avg_time = sum(frame_times) / len(frame_times)
    return 1.0 / avg_time if avg_time > 0 else 0.0


def create_video_writer(
    output_path: str,
    frame_size: Tuple[int, int],
    fps: float = 30.0,
    codec: str = "mp4v"
) -> cv2.VideoWriter:
    """
    Create a video writer for saving output.
    
    Args:
        output_path: Path to output video file
        frame_size: (width, height) of frames
        fps: Frames per second
        codec: Video codec fourcc code
        
    Returns:
        OpenCV VideoWriter object
    """
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
    print(f"[Video] Writer created: {output_path}")
    return writer


def point_in_polygon(point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
    """
    Check if a point is inside a polygon using ray casting.
    
    Args:
        point: (x, y) coordinates
        polygon: List of (x, y) vertices
        
    Returns:
        True if point is inside polygon
    """
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


def ensure_dir(directory: str) -> None:
    """Create directory if it doesn't exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"[Directory] Created: {directory}")
