"""
People Counter Application

Counts people crossing a defined line or entering/exiting regions.
Supports bidirectional counting (in/out).
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class CountingStats:
    """Statistics for people counting."""
    total_in: int = 0
    total_out: int = 0
    current_count: int = 0
    peak_count: int = 0
    timestamps: List[datetime] = field(default_factory=list)


class PeopleCounter:
    """
    People counting application using object tracking.
    
    Counts people crossing a counting line in either direction.
    Maintains statistics and visualizes results.
    """
    
    def __init__(
        self,
        line_start: Tuple[float, float] = (0.0, 0.5),
        line_end: Tuple[float, float] = (1.0, 0.5),
        direction: str = "horizontal",  # "horizontal" (up/down) or "vertical" (left/right)
        person_class_id: int = 0
    ):
        """
        Initialize people counter.
        
        Args:
            line_start: Start point of counting line (normalized 0-1)
            line_end: End point of counting line (normalized 0-1)
            direction: Counting direction - "horizontal" or "vertical"
            person_class_id: Class ID for person (0 in COCO)
        """
        self.line_start = line_start
        self.line_end = line_end
        self.direction = direction
        self.person_class_id = person_class_id
        
        # Counting state
        self.stats = CountingStats()
        self.track_positions: Dict[int, List[Tuple[int, int]]] = {}
        self.counted_tracks: Set[int] = set()
        
        # Frame dimensions (set on first frame)
        self.frame_width = 0
        self.frame_height = 0
        self.line_pt1 = (0, 0)
        self.line_pt2 = (0, 0)
        
        print(f"[PeopleCounter] Initialized with {direction} counting line")
    
    def _init_line(self, frame_width: int, frame_height: int) -> None:
        """Initialize counting line coordinates."""
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        self.line_pt1 = (
            int(self.line_start[0] * frame_width),
            int(self.line_start[1] * frame_height)
        )
        self.line_pt2 = (
            int(self.line_end[0] * frame_width),
            int(self.line_end[1] * frame_height)
        )
    
    def _get_line_position(self) -> float:
        """Get the position value for crossing detection."""
        if self.direction == "horizontal":
            # Use Y coordinate for horizontal line (up/down counting)
            return (self.line_pt1[1] + self.line_pt2[1]) / 2
        else:
            # Use X coordinate for vertical line (left/right counting)
            return (self.line_pt1[0] + self.line_pt2[0]) / 2
    
    def _check_crossing(self, track_id: int, current_pos: Tuple[int, int]) -> Optional[str]:
        """
        Check if a track crossed the counting line.
        
        Returns:
            "in" if crossed going in, "out" if crossed going out, None otherwise
        """
        if track_id not in self.track_positions:
            return None
        
        history = self.track_positions[track_id]
        if len(history) < 2:
            return None
        
        prev_pos = history[-2]
        line_pos = self._get_line_position()
        
        if self.direction == "horizontal":
            # Check Y crossing
            prev_y = prev_pos[1]
            curr_y = current_pos[1]
            
            if prev_y < line_pos <= curr_y:
                return "out"  # Crossed downward
            elif prev_y > line_pos >= curr_y:
                return "in"   # Crossed upward
        else:
            # Check X crossing
            prev_x = prev_pos[0]
            curr_x = current_pos[0]
            
            if prev_x < line_pos <= curr_x:
                return "in"   # Crossed rightward
            elif prev_x > line_pos >= curr_x:
                return "out"  # Crossed leftward
        
        return None
    
    def update(
        self,
        tracks: List[Dict],
        frame: np.ndarray
    ) -> Tuple[int, int, int]:
        """
        Update counter with new tracking results.
        
        Args:
            tracks: List of tracked objects from tracker
            frame: Current video frame
            
        Returns:
            Tuple of (count_in, count_out, current_count)
        """
        h, w = frame.shape[:2]
        
        # Initialize line on first frame
        if self.frame_width == 0:
            self._init_line(w, h)
        
        current_track_ids = set()
        
        for track in tracks:
            track_id = track["track_id"]
            class_id = track.get("class_id", 0)
            
            # Only count people
            if class_id != self.person_class_id:
                continue
            
            current_track_ids.add(track_id)
            
            # Get center position
            center = track.get("center")
            if center is None:
                x1, y1, x2, y2 = track["bbox"]
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Update position history
            if track_id not in self.track_positions:
                self.track_positions[track_id] = []
            self.track_positions[track_id].append(center)
            
            # Limit history
            if len(self.track_positions[track_id]) > 50:
                self.track_positions[track_id] = self.track_positions[track_id][-50:]
            
            # Check for crossing (only count once per track)
            if track_id not in self.counted_tracks:
                crossing = self._check_crossing(track_id, center)
                
                if crossing == "in":
                    self.stats.total_in += 1
                    self.stats.current_count += 1
                    self.counted_tracks.add(track_id)
                    self.stats.timestamps.append(datetime.now())
                    print(f"[Counter] Person IN - Total In: {self.stats.total_in}")
                    
                elif crossing == "out":
                    self.stats.total_out += 1
                    self.stats.current_count = max(0, self.stats.current_count - 1)
                    self.counted_tracks.add(track_id)
                    self.stats.timestamps.append(datetime.now())
                    print(f"[Counter] Person OUT - Total Out: {self.stats.total_out}")
        
        # Update peak count
        self.stats.peak_count = max(self.stats.peak_count, self.stats.current_count)
        
        # Clean up old tracks
        old_tracks = set(self.track_positions.keys()) - current_track_ids
        for track_id in old_tracks:
            del self.track_positions[track_id]
            self.counted_tracks.discard(track_id)
        
        return self.stats.total_in, self.stats.total_out, self.stats.current_count
    
    def draw(
        self,
        frame: np.ndarray,
        show_line: bool = True,
        show_counts: bool = True,
        show_stats: bool = True
    ) -> np.ndarray:
        """
        Draw counting visualization on frame.
        
        Args:
            frame: Input frame
            show_line: Whether to draw counting line
            show_counts: Whether to show in/out counts
            show_stats: Whether to show detailed stats
            
        Returns:
            Annotated frame
        """
        h, w = frame.shape[:2]
        
        if self.frame_width == 0:
            self._init_line(w, h)
        
        # Draw counting line
        if show_line:
            cv2.line(frame, self.line_pt1, self.line_pt2, (0, 255, 255), 3)
            
            # Draw arrows indicating direction
            mid_x = (self.line_pt1[0] + self.line_pt2[0]) // 2
            mid_y = (self.line_pt1[1] + self.line_pt2[1]) // 2
            
            if self.direction == "horizontal":
                # Draw up/down arrows
                cv2.arrowedLine(frame, (mid_x, mid_y), (mid_x, mid_y - 30), (0, 255, 0), 2, tipLength=0.3)
                cv2.arrowedLine(frame, (mid_x, mid_y), (mid_x, mid_y + 30), (0, 0, 255), 2, tipLength=0.3)
            else:
                # Draw left/right arrows
                cv2.arrowedLine(frame, (mid_x, mid_y), (mid_x + 30, mid_y), (0, 255, 0), 2, tipLength=0.3)
                cv2.arrowedLine(frame, (mid_x, mid_y), (mid_x - 30, mid_y), (0, 0, 255), 2, tipLength=0.3)
        
        # Draw counts
        if show_counts:
            # Background for counts
            cv2.rectangle(frame, (10, h - 100), (200, h - 10), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, h - 100), (200, h - 10), (255, 255, 255), 2)
            
            cv2.putText(frame, f"IN:  {self.stats.total_in}", (20, h - 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"OUT: {self.stats.total_out}", (20, h - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Draw detailed stats
        if show_stats:
            cv2.rectangle(frame, (w - 220, 10), (w - 10, 100), (0, 0, 0), -1)
            cv2.rectangle(frame, (w - 220, 10), (w - 10, 100), (255, 255, 255), 2)
            
            cv2.putText(frame, f"Current: {self.stats.current_count}", (w - 210, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Peak: {self.stats.peak_count}", (w - 210, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Total: {self.stats.total_in + self.stats.total_out}", (w - 210, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def get_stats(self) -> Dict:
        """Get counting statistics."""
        return {
            "total_in": self.stats.total_in,
            "total_out": self.stats.total_out,
            "current_count": self.stats.current_count,
            "peak_count": self.stats.peak_count,
            "net_flow": self.stats.total_in - self.stats.total_out
        }
    
    def reset(self) -> None:
        """Reset counter state."""
        self.stats = CountingStats()
        self.track_positions.clear()
        self.counted_tracks.clear()
        print("[Counter] Reset")
