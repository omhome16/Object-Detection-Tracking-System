"""
DeepSORT Multi-Object Tracker Module

Real-time multi-object tracking using DeepSORT algorithm.
Maintains persistent IDs across frames for detected objects.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from deep_sort_realtime.deepsort_tracker import DeepSort


class DeepSORTTracker:
    """
    DeepSORT-based multi-object tracker.
    
    Combines appearance features (deep learning) with motion information
    (Kalman filter) for robust tracking across frames.
    
    Attributes:
        tracker: DeepSort tracker instance
        tracks: Dictionary of active tracks
    """
    
    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.3,
        nn_budget: Optional[int] = 100,
        embedder: str = "mobilenet",
        half: bool = False,
        embedder_gpu: bool = True
    ):
        """
        Initialize the DeepSORT tracker.
        
        Args:
            max_age: Maximum frames to keep a track alive without detection
            n_init: Number of frames before confirming a track
            max_iou_distance: Maximum IoU distance for matching
            max_cosine_distance: Maximum cosine distance for appearance matching
            nn_budget: Maximum size of appearance feature buffer
            embedder: Feature extraction model ('mobilenet', 'torchreid', 'clip_RN50')
            half: Use FP16 for embedder (faster on supported GPUs)
            embedder_gpu: Use GPU for embedder
        """
        self.max_age = max_age
        self.n_init = n_init
        
        print(f"[Tracker] Initializing DeepSORT with embedder: {embedder}")
        
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
            max_cosine_distance=max_cosine_distance,
            nn_budget=nn_budget,
            embedder=embedder,
            half=half,
            embedder_gpu=embedder_gpu
        )
        
        # Track history for trail visualization
        self.track_history: Dict[int, List[Tuple[int, int]]] = {}
        self.track_classes: Dict[int, int] = {}
        
        print("[Tracker] DeepSORT initialized successfully")
    
    def update(
        self,
        frame: np.ndarray,
        bboxes: List[List[int]],
        confidences: List[float],
        class_ids: List[int]
    ) -> List[Dict[str, Any]]:
        """
        Update tracker with new detections.
        
        Args:
            frame: Current video frame (BGR format)
            bboxes: List of bounding boxes in LTWH format [x, y, w, h]
            confidences: List of detection confidence scores
            class_ids: List of class IDs for each detection
            
        Returns:
            List of tracked objects, each containing:
                - track_id: Unique persistent ID
                - bbox: [x1, y1, x2, y2] bounding box in XYXY format
                - class_id: Object class ID
                - confirmed: Whether track is confirmed
                - center: (cx, cy) center point of bounding box
        """
        # Prepare detections for DeepSORT
        # Format: [[x1, y1, w, h, confidence, class_id], ...]
        detections = []
        for bbox, conf, cls_id in zip(bboxes, confidences, class_ids):
            detections.append((bbox, conf, cls_id))
        
        # Update tracker
        tracks = self.tracker.update_tracks(detections, frame=frame)
        
        # Process tracks
        tracked_objects = []
        
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            track_id = track.track_id
            ltrb = track.to_ltrb()  # [left, top, right, bottom]
            
            x1, y1, x2, y2 = map(int, ltrb)
            
            # Calculate center point
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            # Get class ID (from detection)
            class_id = track.get_det_class()
            if class_id is not None:
                self.track_classes[track_id] = class_id
            else:
                class_id = self.track_classes.get(track_id, 0)
            
            # Update track history
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append((cx, cy))
            
            # Limit history length
            if len(self.track_history[track_id]) > 50:
                self.track_history[track_id] = self.track_history[track_id][-50:]
            
            tracked_objects.append({
                "track_id": track_id,
                "bbox": [x1, y1, x2, y2],
                "class_id": class_id,
                "confirmed": track.is_confirmed(),
                "center": (cx, cy),
                "age": track.age
            })
        
        # Clean up old track histories
        active_ids = {t["track_id"] for t in tracked_objects}
        old_ids = [tid for tid in self.track_history if tid not in active_ids]
        for tid in old_ids:
            # Keep for a bit longer for trail visualization
            if len(self.track_history[tid]) > 0:
                self.track_history[tid] = self.track_history[tid][1:]
            if len(self.track_history[tid]) == 0:
                del self.track_history[tid]
                if tid in self.track_classes:
                    del self.track_classes[tid]
        
        return tracked_objects
    
    def get_track_history(self, track_id: int) -> List[Tuple[int, int]]:
        """Get the position history for a specific track."""
        return self.track_history.get(track_id, [])
    
    def get_all_track_histories(self) -> Dict[int, List[Tuple[int, int]]]:
        """Get position histories for all tracks."""
        return self.track_history.copy()
    
    def reset(self) -> None:
        """Reset the tracker state."""
        self.tracker = DeepSort(
            max_age=self.max_age,
            n_init=self.n_init
        )
        self.track_history.clear()
        self.track_classes.clear()
        print("[Tracker] Tracker reset")
    
    def get_active_track_count(self) -> int:
        """Get the number of currently active tracks."""
        return len([tid for tid, hist in self.track_history.items() if len(hist) > 0])


class SimpleTracker:
    """
    Simple centroid-based tracker for lightweight tracking.
    Uses IoU matching without deep features.
    """
    
    def __init__(self, max_disappeared: int = 30, min_iou: float = 0.3):
        """
        Initialize simple tracker.
        
        Args:
            max_disappeared: Max frames before deleting track
            min_iou: Minimum IoU for matching
        """
        self.next_id = 0
        self.tracks: Dict[int, Dict] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.min_iou = min_iou
    
    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate IoU between two boxes in XYXY format."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dicts with 'bbox' and 'class_id'
            
        Returns:
            List of tracked objects with persistent 'track_id'
        """
        if len(detections) == 0:
            # Mark all as disappeared
            for track_id in list(self.disappeared.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    del self.tracks[track_id]
                    del self.disappeared[track_id]
            return []
        
        if len(self.tracks) == 0:
            # Initialize new tracks
            for det in detections:
                self._register(det)
        else:
            # Match detections to existing tracks
            track_ids = list(self.tracks.keys())
            track_boxes = [self.tracks[tid]["bbox"] for tid in track_ids]
            
            used_tracks = set()
            used_dets = set()
            
            # Calculate IoU matrix and match
            for det_idx, det in enumerate(detections):
                best_iou = 0
                best_track_idx = -1
                
                for track_idx, track_box in enumerate(track_boxes):
                    if track_idx in used_tracks:
                        continue
                    iou = self._calculate_iou(det["bbox"], track_box)
                    if iou > best_iou and iou >= self.min_iou:
                        best_iou = iou
                        best_track_idx = track_idx
                
                if best_track_idx >= 0:
                    track_id = track_ids[best_track_idx]
                    self.tracks[track_id] = det.copy()
                    self.tracks[track_id]["track_id"] = track_id
                    self.disappeared[track_id] = 0
                    used_tracks.add(best_track_idx)
                    used_dets.add(det_idx)
            
            # Handle unmatched tracks
            for track_idx, track_id in enumerate(track_ids):
                if track_idx not in used_tracks:
                    self.disappeared[track_id] += 1
                    if self.disappeared[track_id] > self.max_disappeared:
                        del self.tracks[track_id]
                        del self.disappeared[track_id]
            
            # Register new tracks for unmatched detections
            for det_idx, det in enumerate(detections):
                if det_idx not in used_dets:
                    self._register(det)
        
        return list(self.tracks.values())
    
    def _register(self, detection: Dict) -> int:
        """Register a new track."""
        track_id = self.next_id
        self.next_id += 1
        
        self.tracks[track_id] = detection.copy()
        self.tracks[track_id]["track_id"] = track_id
        self.disappeared[track_id] = 0
        
        return track_id


# Quick test
if __name__ == "__main__":
    import cv2
    from detector import YOLODetector
    
    # Initialize
    detector = YOLODetector(target_classes=[0])  # People only
    tracker = DeepSORTTracker()
    
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect
        bboxes, confidences, class_ids = detector.detect_for_tracker(frame)
        
        # Track
        tracks = tracker.update(frame, bboxes, confidences, class_ids)
        
        # Draw
        for track in tracks:
            x1, y1, x2, y2 = track["bbox"]
            track_id = track["track_id"]
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Draw trail
            history = tracker.get_track_history(track_id)
            for i in range(1, len(history)):
                cv2.line(frame, history[i-1], history[i], (0, 255, 255), 2)
        
        cv2.imshow("DeepSORT Tracking", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
