"""
YOLO Object Detector Module

Real-time object detection using YOLOv8 from Ultralytics.
Supports multiple model sizes and configurable detection parameters.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from ultralytics import YOLO


class YOLODetector:
    """
    YOLOv8-based object detector for real-time detection.
    
    Attributes:
        model: YOLOv8 model instance
        confidence_threshold: Minimum confidence for detections
        iou_threshold: IoU threshold for NMS
        target_classes: List of class IDs to detect (None = all)
    """
    
    # COCO class names for reference
    COCO_CLASSES = {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
        5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
        10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
        14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
        20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
        25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
        30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
        35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket',
        39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife',
        44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich',
        49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza',
        54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant',
        59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop',
        64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
        69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
        74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
        79: 'toothbrush'
    }
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        target_classes: Optional[List[int]] = None,
        device: str = "auto"
    ):
        """
        Initialize the YOLO detector.
        
        Args:
            model_path: Path to YOLO model weights or model name
            confidence_threshold: Minimum confidence score for detections
            iou_threshold: IoU threshold for non-max suppression
            target_classes: List of class IDs to detect (None = all classes)
            device: Device to run inference ('auto', 'cpu', 'cuda', 'mps')
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes
        self.device = device
        
        # Load model
        print(f"[Detector] Loading YOLOv8 model: {model_path}")
        self.model = YOLO(model_path)
        
        # Set device
        if device != "auto":
            self.model.to(device)
            
        print(f"[Detector] Model loaded successfully on {self.model.device}")
    
    def detect(
        self, 
        frame: np.ndarray,
        verbose: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Perform object detection on a frame.
        
        Args:
            frame: Input image as numpy array (BGR format)
            verbose: Whether to print detection info
            
        Returns:
            List of detection dictionaries, each containing:
                - bbox: [x1, y1, x2, y2] bounding box coordinates
                - confidence: Detection confidence score
                - class_id: COCO class ID
                - class_name: Human-readable class name
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            verbose=verbose
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            if boxes is None or len(boxes) == 0:
                continue
                
            for box in boxes:
                # Get bounding box coordinates
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, xyxy)
                
                # Get confidence and class
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = self.COCO_CLASSES.get(class_id, f"class_{class_id}")
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": class_name
                })
        
        return detections
    
    def detect_for_tracker(
        self, 
        frame: np.ndarray
    ) -> Tuple[List[Tuple[int, int, int, int]], List[float], List[int]]:
        """
        Perform detection and return results in format suitable for DeepSORT.
        
        Args:
            frame: Input image as numpy array (BGR format)
            
        Returns:
            Tuple of:
                - bboxes: List of (x1, y1, w, h) bounding boxes (LTWH format)
                - confidences: List of confidence scores
                - class_ids: List of class IDs
        """
        detections = self.detect(frame)
        
        bboxes = []
        confidences = []
        class_ids = []
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Convert to LTWH format (left, top, width, height)
            w = x2 - x1
            h = y2 - y1
            bboxes.append([x1, y1, w, h])
            confidences.append(det["confidence"])
            class_ids.append(det["class_id"])
        
        return bboxes, confidences, class_ids
    
    def get_class_name(self, class_id: int) -> str:
        """Get human-readable class name from class ID."""
        return self.COCO_CLASSES.get(class_id, f"class_{class_id}")
    
    def set_target_classes(self, classes: Optional[List[int]]) -> None:
        """Update target classes to detect."""
        self.target_classes = classes
        print(f"[Detector] Target classes updated: {classes}")
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Update confidence threshold."""
        self.confidence_threshold = threshold
        print(f"[Detector] Confidence threshold updated: {threshold}")


# Quick test
if __name__ == "__main__":
    import cv2
    
    # Initialize detector
    detector = YOLODetector(
        model_path="yolov8n.pt",
        confidence_threshold=0.5,
        target_classes=[0]  # Detect only people
    )
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Detect
        detections = detector.detect(frame)
        
        # Draw detections
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imshow("YOLOv8 Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
