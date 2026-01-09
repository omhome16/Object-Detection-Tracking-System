"""
Retail Analytics Application

Analyzes customer behavior in retail environments.
Features: zone-based dwell time, customer paths, heatmaps.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict


@dataclass
class CustomerData:
    """Data for a single customer track."""
    track_id: int
    entry_time: datetime
    last_seen: datetime
    positions: List[Tuple[int, int]] = field(default_factory=list)
    zones_visited: Set[str] = field(default_factory=set)
    zone_dwell_times: Dict[str, float] = field(default_factory=dict)


class RetailAnalytics:
    """
    Retail analytics application for customer behavior analysis.
    
    Features:
    - Zone-based dwell time analysis
    - Customer path tracking
    - Heatmap generation
    - Peak hour analysis
    """
    
    def __init__(
        self,
        zones: Optional[Dict[str, List[List[float]]]] = None,
        dwell_threshold: float = 5.0,  # seconds
        generate_heatmap: bool = True,
        person_class_id: int = 0
    ):
        """
        Initialize retail analytics.
        
        Args:
            zones: Dictionary of zone_name -> polygon points (normalized 0-1)
            dwell_threshold: Minimum seconds to count as "dwelling"
            generate_heatmap: Whether to maintain a heatmap
            person_class_id: Class ID for persons
        """
        self.zones = zones or {
            "entrance": [[0.0, 0.0], [0.3, 0.0], [0.3, 0.4], [0.0, 0.4]],
            "display": [[0.3, 0.0], [0.7, 0.0], [0.7, 0.6], [0.3, 0.6]],
            "checkout": [[0.7, 0.0], [1.0, 0.0], [1.0, 0.5], [0.7, 0.5]]
        }
        self.dwell_threshold = dwell_threshold
        self.generate_heatmap = generate_heatmap
        self.person_class_id = person_class_id
        
        # Customer tracking
        self.customers: Dict[int, CustomerData] = {}
        self.completed_customers: List[CustomerData] = []
        
        # Zone statistics
        self.zone_visitors: Dict[str, Set[int]] = defaultdict(set)
        self.zone_dwell_times: Dict[str, List[float]] = defaultdict(list)
        
        # Heatmap
        self.heatmap: Optional[np.ndarray] = None
        
        # Frame dimensions
        self.frame_width = 0
        self.frame_height = 0
        self.zone_polygons: Dict[str, np.ndarray] = {}
        
        # Zone colors for visualization
        self.zone_colors = {
            "entrance": (0, 255, 0),    # Green
            "display": (255, 165, 0),   # Orange
            "checkout": (0, 0, 255),    # Red
        }
        
        print(f"[RetailAnalytics] Initialized with {len(self.zones)} zones")
    
    def _init_zones(self, frame_width: int, frame_height: int) -> None:
        """Initialize zone polygons."""
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        for zone_name, points in self.zones.items():
            self.zone_polygons[zone_name] = np.array([
                [int(p[0] * frame_width), int(p[1] * frame_height)]
                for p in points
            ], np.int32)
        
        # Initialize heatmap
        if self.generate_heatmap:
            self.heatmap = np.zeros((frame_height, frame_width), dtype=np.float32)
    
    def _get_zone(self, point: Tuple[int, int]) -> Optional[str]:
        """Get which zone a point is in."""
        for zone_name, polygon in self.zone_polygons.items():
            if cv2.pointPolygonTest(polygon, point, False) >= 0:
                return zone_name
        return None
    
    def _update_heatmap(self, point: Tuple[int, int]) -> None:
        """Update heatmap with a position."""
        if self.heatmap is None:
            return
        
        x, y = point
        # Add gaussian blob
        radius = 20
        y_min = max(0, y - radius)
        y_max = min(self.frame_height, y + radius)
        x_min = max(0, x - radius)
        x_max = min(self.frame_width, x + radius)
        
        for yi in range(y_min, y_max):
            for xi in range(x_min, x_max):
                dist = np.sqrt((xi - x)**2 + (yi - y)**2)
                if dist < radius:
                    self.heatmap[yi, xi] += np.exp(-dist**2 / (2 * (radius/3)**2))
    
    def update(
        self,
        tracks: List[Dict],
        frame: np.ndarray
    ) -> Dict[str, any]:
        """
        Update analytics with new tracking results.
        
        Args:
            tracks: List of tracked objects
            frame: Current video frame
            
        Returns:
            Dictionary of analytics metrics
        """
        h, w = frame.shape[:2]
        current_time = datetime.now()
        
        # Initialize on first frame
        if self.frame_width == 0:
            self._init_zones(w, h)
        
        current_track_ids = set()
        
        for track in tracks:
            track_id = track["track_id"]
            class_id = track.get("class_id", 0)
            
            # Only analyze people
            if class_id != self.person_class_id:
                continue
            
            current_track_ids.add(track_id)
            
            # Get center position
            center = track.get("center")
            if center is None:
                x1, y1, x2, y2 = track["bbox"]
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Initialize customer if new
            if track_id not in self.customers:
                self.customers[track_id] = CustomerData(
                    track_id=track_id,
                    entry_time=current_time,
                    last_seen=current_time
                )
            
            customer = self.customers[track_id]
            customer.last_seen = current_time
            customer.positions.append(center)
            
            # Limit position history
            if len(customer.positions) > 500:
                customer.positions = customer.positions[-500:]
            
            # Update heatmap
            if self.generate_heatmap:
                self._update_heatmap(center)
            
            # Check zone
            current_zone = self._get_zone(center)
            if current_zone:
                customer.zones_visited.add(current_zone)
                self.zone_visitors[current_zone].add(track_id)
                
                # Update dwell time for zone
                if current_zone not in customer.zone_dwell_times:
                    customer.zone_dwell_times[current_zone] = 0.0
                customer.zone_dwell_times[current_zone] += 1/30  # Assume 30 FPS
        
        # Handle completed customers (left the scene)
        completed = set(self.customers.keys()) - current_track_ids
        for track_id in completed:
            customer = self.customers.pop(track_id)
            
            # Record dwell times above threshold
            for zone, dwell in customer.zone_dwell_times.items():
                if dwell >= self.dwell_threshold:
                    self.zone_dwell_times[zone].append(dwell)
            
            self.completed_customers.append(customer)
        
        return self.get_current_metrics()
    
    def get_current_metrics(self) -> Dict:
        """Get current analytics metrics."""
        metrics = {
            "active_customers": len(self.customers),
            "total_visitors": len(self.completed_customers) + len(self.customers),
            "zones": {}
        }
        
        for zone_name in self.zones.keys():
            visitors = len(self.zone_visitors.get(zone_name, set()))
            dwell_times = self.zone_dwell_times.get(zone_name, [])
            
            metrics["zones"][zone_name] = {
                "visitors": visitors,
                "avg_dwell_time": np.mean(dwell_times) if dwell_times else 0,
                "max_dwell_time": max(dwell_times) if dwell_times else 0
            }
        
        return metrics
    
    def draw(
        self,
        frame: np.ndarray,
        show_zones: bool = True,
        show_paths: bool = True,
        show_heatmap: bool = False,
        show_stats: bool = True
    ) -> np.ndarray:
        """
        Draw analytics visualization on frame.
        
        Args:
            frame: Input frame
            show_zones: Whether to draw zone boundaries
            show_paths: Whether to draw customer paths
            show_heatmap: Whether to overlay heatmap
            show_stats: Whether to show statistics panel
            
        Returns:
            Annotated frame
        """
        h, w = frame.shape[:2]
        
        if self.frame_width == 0:
            self._init_zones(w, h)
        
        # Apply heatmap overlay
        if show_heatmap and self.heatmap is not None:
            # Normalize heatmap
            heatmap_norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
            heatmap_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
            cv2.addWeighted(heatmap_color, 0.3, frame, 0.7, 0, frame)
        
        # Draw zones
        if show_zones:
            for zone_name, polygon in self.zone_polygons.items():
                color = self.zone_colors.get(zone_name, (128, 128, 128))
                
                # Semi-transparent fill
                overlay = frame.copy()
                cv2.fillPoly(overlay, [polygon], color)
                cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                
                # Border
                cv2.polylines(frame, [polygon], True, color, 2)
                
                # Label
                centroid = polygon.mean(axis=0).astype(int)
                visitors = len(self.zone_visitors.get(zone_name, set()))
                label = f"{zone_name}: {visitors}"
                cv2.putText(frame, label, tuple(centroid),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw customer paths
        if show_paths:
            for customer in self.customers.values():
                if len(customer.positions) > 1:
                    # Draw path with fading
                    for i in range(1, len(customer.positions)):
                        alpha = i / len(customer.positions)
                        color = (int(255 * alpha), int(165 * alpha), 0)
                        cv2.line(frame, customer.positions[i-1], 
                                customer.positions[i], color, 1)
        
        # Draw stats panel
        if show_stats:
            metrics = self.get_current_metrics()
            
            panel_width = 200
            panel_height = 30 + 50 * len(self.zones)
            
            cv2.rectangle(frame, (w - panel_width - 10, 10), 
                         (w - 10, 10 + panel_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (w - panel_width - 10, 10), 
                         (w - 10, 10 + panel_height), (255, 255, 255), 2)
            
            y_offset = 35
            cv2.putText(frame, f"Active: {metrics['active_customers']}", 
                       (w - panel_width, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            for zone_name, zone_stats in metrics["zones"].items():
                y_offset += 20
                cv2.putText(frame, f"{zone_name}:", (w - panel_width, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                y_offset += 15
                cv2.putText(frame, f"  {zone_stats['visitors']} visitors", 
                           (w - panel_width, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                y_offset += 15
                cv2.putText(frame, f"  Avg: {zone_stats['avg_dwell_time']:.1f}s", 
                           (w - panel_width, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
        
        return frame
    
    def get_heatmap_image(self) -> Optional[np.ndarray]:
        """Get the current heatmap as a colored image."""
        if self.heatmap is None:
            return None
        
        heatmap_norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
    
    def get_customer_journeys(self) -> List[Dict]:
        """Get summary of all customer journeys."""
        journeys = []
        
        for customer in self.completed_customers:
            duration = (customer.last_seen - customer.entry_time).total_seconds()
            
            journeys.append({
                "track_id": customer.track_id,
                "duration_seconds": duration,
                "zones_visited": list(customer.zones_visited),
                "zone_dwell_times": customer.zone_dwell_times,
                "path_length": len(customer.positions)
            })
        
        return journeys
    
    def reset(self) -> None:
        """Reset analytics state."""
        self.customers.clear()
        self.completed_customers.clear()
        self.zone_visitors.clear()
        self.zone_dwell_times.clear()
        
        if self.heatmap is not None:
            self.heatmap.fill(0)
        
        print("[RetailAnalytics] Reset")
