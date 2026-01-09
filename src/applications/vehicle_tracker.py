"""
Vehicle Tracker Application

Tracks vehicles (cars, trucks, buses, motorcycles) and provides
traffic flow analysis, counting, and optional speed estimation.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime
import time


@dataclass 
class VehicleStats:
    """Statistics for vehicle tracking."""
    total_vehicles: int = 0
    cars: int = 0
    trucks: int = 0
    buses: int = 0
    motorcycles: int = 0
    timestamps: List[datetime] = field(default_factory=list)


class VehicleTracker:
    """
    Vehicle tracking and counting application.
    
    Tracks vehicles crossing a counting region, categorizes by type,
    and provides traffic flow statistics.
    """
    
    # Vehicle class IDs from COCO dataset
    VEHICLE_CLASSES = {
        2: "car",
        3: "motorcycle", 
        5: "bus",
        7: "truck"
    }
    
    # Colors for different vehicle types (BGR)
    VEHICLE_COLORS = {
        2: (255, 0, 0),     # Car - Blue
        3: (0, 255, 255),   # Motorcycle - Yellow
        5: (255, 255, 0),   # Bus - Cyan
        7: (0, 0, 255)      # Truck - Red
    }
    
    def __init__(
        self,
        roi_points: Optional[List[List[float]]] = None,
        counting_line_y: float = 0.6,
        speed_estimation: bool = False,
        pixels_per_meter: float = 10.0
    ):
        """
        Initialize vehicle tracker.
        
        Args:
            roi_points: Region of interest polygon (normalized 0-1)
            counting_line_y: Y position of counting line (normalized)
            speed_estimation: Whether to estimate vehicle speed
            pixels_per_meter: Calibration for speed estimation
        """
        self.roi_points = roi_points or [
            [0.0, 0.3], [1.0, 0.3], [1.0, 0.9], [0.0, 0.9]
        ]
        self.counting_line_y = counting_line_y
        self.speed_estimation = speed_estimation
        self.pixels_per_meter = pixels_per_meter
        
        # Tracking state
        self.stats = VehicleStats()
        self.track_positions: Dict[int, List[Tuple[int, int, float]]] = {}  # (x, y, timestamp)
        self.counted_tracks: Set[int] = set()
        self.track_speeds: Dict[int, float] = {}
        
        # Frame dimensions
        self.frame_width = 0
        self.frame_height = 0
        self.roi_polygon = None
        self.counting_line_pixel_y = 0
        
        print(f"[VehicleTracker] Initialized (speed estimation: {speed_estimation})")
    
    def _init_roi(self, frame_width: int, frame_height: int) -> None:
        """Initialize ROI polygon coordinates."""
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        self.roi_polygon = np.array([
            [int(p[0] * frame_width), int(p[1] * frame_height)]
            for p in self.roi_points
        ], np.int32)
        
        self.counting_line_pixel_y = int(self.counting_line_y * frame_height)
    
    def _point_in_roi(self, point: Tuple[int, int]) -> bool:
        """Check if point is inside ROI."""
        if self.roi_polygon is None:
            return True
        return cv2.pointPolygonTest(self.roi_polygon, point, False) >= 0
    
    def _estimate_speed(self, track_id: int) -> float:
        """
        Estimate vehicle speed from position history.
        
        Returns:
            Estimated speed in km/h
        """
        if track_id not in self.track_positions:
            return 0.0
        
        history = self.track_positions[track_id]
        if len(history) < 5:
            return 0.0
        
        # Calculate average speed over last few frames
        total_distance = 0
        total_time = 0
        
        for i in range(1, min(10, len(history))):
            x1, y1, t1 = history[-i-1]
            x2, y2, t2 = history[-i]
            
            distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            time_diff = t2 - t1
            
            if time_diff > 0:
                total_distance += distance
                total_time += time_diff
        
        if total_time == 0:
            return 0.0
        
        # Convert to km/h
        speed_pixels_per_sec = total_distance / total_time
        speed_meters_per_sec = speed_pixels_per_sec / self.pixels_per_meter
        speed_kmh = speed_meters_per_sec * 3.6
        
        return min(speed_kmh, 200)  # Cap at reasonable max
    
    def _check_crossing(self, track_id: int, current_y: int) -> bool:
        """Check if vehicle crossed the counting line."""
        if track_id not in self.track_positions:
            return False
        
        history = self.track_positions[track_id]
        if len(history) < 2:
            return False
        
        prev_y = history[-2][1]
        line_y = self.counting_line_pixel_y
        
        # Check if crossed downward (typical traffic direction)
        if prev_y < line_y <= current_y:
            return True
        # Also count upward crossing
        if prev_y > line_y >= current_y:
            return True
        
        return False
    
    def update(
        self,
        tracks: List[Dict],
        frame: np.ndarray
    ) -> Tuple[int, Dict[str, int]]:
        """
        Update tracker with new tracking results.
        
        Args:
            tracks: List of tracked objects
            frame: Current video frame
            
        Returns:
            Tuple of (total_count, counts_by_type)
        """
        h, w = frame.shape[:2]
        current_time = time.time()
        
        # Initialize on first frame
        if self.frame_width == 0:
            self._init_roi(w, h)
        
        current_track_ids = set()
        
        for track in tracks:
            track_id = track["track_id"]
            class_id = track.get("class_id", 0)
            
            # Only track vehicles
            if class_id not in self.VEHICLE_CLASSES:
                continue
            
            current_track_ids.add(track_id)
            
            # Get center position
            center = track.get("center")
            if center is None:
                x1, y1, x2, y2 = track["bbox"]
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Check if in ROI
            if not self._point_in_roi(center):
                continue
            
            # Update position history
            if track_id not in self.track_positions:
                self.track_positions[track_id] = []
            self.track_positions[track_id].append((*center, current_time))
            
            # Limit history
            if len(self.track_positions[track_id]) > 100:
                self.track_positions[track_id] = self.track_positions[track_id][-100:]
            
            # Estimate speed
            if self.speed_estimation:
                self.track_speeds[track_id] = self._estimate_speed(track_id)
            
            # Check for counting line crossing
            if track_id not in self.counted_tracks:
                if self._check_crossing(track_id, center[1]):
                    self.stats.total_vehicles += 1
                    self.counted_tracks.add(track_id)
                    self.stats.timestamps.append(datetime.now())
                    
                    # Update type-specific counts
                    vehicle_type = self.VEHICLE_CLASSES[class_id]
                    if vehicle_type == "car":
                        self.stats.cars += 1
                    elif vehicle_type == "truck":
                        self.stats.trucks += 1
                    elif vehicle_type == "bus":
                        self.stats.buses += 1
                    elif vehicle_type == "motorcycle":
                        self.stats.motorcycles += 1
                    
                    print(f"[VehicleTracker] {vehicle_type.upper()} counted - Total: {self.stats.total_vehicles}")
        
        # Clean up old tracks
        old_tracks = set(self.track_positions.keys()) - current_track_ids
        for track_id in old_tracks:
            del self.track_positions[track_id]
            self.counted_tracks.discard(track_id)
            if track_id in self.track_speeds:
                del self.track_speeds[track_id]
        
        counts_by_type = {
            "car": self.stats.cars,
            "truck": self.stats.trucks,
            "bus": self.stats.buses,
            "motorcycle": self.stats.motorcycles
        }
        
        return self.stats.total_vehicles, counts_by_type
    
    def draw(
        self,
        frame: np.ndarray,
        tracks: List[Dict],
        show_roi: bool = True,
        show_line: bool = True,
        show_counts: bool = True,
        show_speed: bool = True
    ) -> np.ndarray:
        """
        Draw vehicle tracking visualization on frame.
        
        Args:
            frame: Input frame
            tracks: Current tracked objects
            show_roi: Whether to draw ROI
            show_line: Whether to draw counting line
            show_counts: Whether to show vehicle counts
            show_speed: Whether to show speed estimates
            
        Returns:
            Annotated frame
        """
        h, w = frame.shape[:2]
        
        if self.frame_width == 0:
            self._init_roi(w, h)
        
        # Draw ROI
        if show_roi and self.roi_polygon is not None:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.roi_polygon], (255, 0, 255))
            cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
            cv2.polylines(frame, [self.roi_polygon], True, (255, 0, 255), 2)
        
        # Draw counting line
        if show_line:
            cv2.line(frame, (0, self.counting_line_pixel_y), 
                    (w, self.counting_line_pixel_y), (0, 255, 255), 2)
        
        # Draw vehicle info on each track
        for track in tracks:
            class_id = track.get("class_id", 0)
            if class_id not in self.VEHICLE_CLASSES:
                continue
            
            track_id = track["track_id"]
            x1, y1, x2, y2 = track["bbox"]
            color = self.VEHICLE_COLORS.get(class_id, (255, 255, 255))
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Label
            label = f"ID:{track_id} {self.VEHICLE_CLASSES[class_id]}"
            if show_speed and track_id in self.track_speeds:
                speed = self.track_speeds[track_id]
                label += f" {speed:.0f}km/h"
            
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw counts panel
        if show_counts:
            panel_h = 130
            cv2.rectangle(frame, (10, 10), (180, 10 + panel_h), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (180, 10 + panel_h), (255, 255, 255), 2)
            
            y_offset = 35
            cv2.putText(frame, f"Total: {self.stats.total_vehicles}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_offset += 25
            cv2.putText(frame, f"Cars: {self.stats.cars}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.VEHICLE_COLORS[2], 2)
            
            y_offset += 22
            cv2.putText(frame, f"Trucks: {self.stats.trucks}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.VEHICLE_COLORS[7], 2)
            
            y_offset += 22
            cv2.putText(frame, f"Buses: {self.stats.buses}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.VEHICLE_COLORS[5], 2)
            
            y_offset += 22
            cv2.putText(frame, f"Motorcycles: {self.stats.motorcycles}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.VEHICLE_COLORS[3], 2)
        
        return frame
    
    def get_stats(self) -> Dict:
        """Get vehicle tracking statistics."""
        return {
            "total_vehicles": self.stats.total_vehicles,
            "cars": self.stats.cars,
            "trucks": self.stats.trucks,
            "buses": self.stats.buses,
            "motorcycles": self.stats.motorcycles
        }
    
    def get_traffic_flow(self, time_window_seconds: int = 60) -> float:
        """
        Calculate traffic flow rate.
        
        Args:
            time_window_seconds: Time window for calculation
            
        Returns:
            Vehicles per minute
        """
        if not self.stats.timestamps:
            return 0.0
        
        now = datetime.now()
        recent = [t for t in self.stats.timestamps 
                  if (now - t).total_seconds() <= time_window_seconds]
        
        return len(recent) * (60 / time_window_seconds)
    
    def reset(self) -> None:
        """Reset tracker state."""
        self.stats = VehicleStats()
        self.track_positions.clear()
        self.counted_tracks.clear()
        self.track_speeds.clear()
        print("[VehicleTracker] Reset")
