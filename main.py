"""
Object Detection + Tracking System
===================================

Real-time object detection using YOLOv8 and multi-object tracking with DeepSORT.

Applications:
- People counting
- Vehicle tracking
- Retail analytics

Usage:
    python main.py --source 0 --mode people --show
    python main.py --source video.mp4 --mode vehicle --save
    python main.py --source 0 --mode retail --show --save
"""

import argparse
import os
import sys
import time
import cv2
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detector import YOLODetector
from src.tracker import DeepSORTTracker
from src.utils import load_config, draw_tracks, FPSCounter, ensure_dir
from src.applications import PeopleCounter, VehicleTracker, RetailAnalytics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Object Detection + Tracking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Webcam with people counting:
    python main.py --source 0 --mode people --show
    
  Video file with vehicle tracking:
    python main.py --source traffic.mp4 --mode vehicle --save
    
  Retail analytics with heatmap:
    python main.py --source store.mp4 --mode retail --show --heatmap
        """
    )
    
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="0",
        help="Video source: webcam index (0, 1, ...) or video file path"
    )
    
    parser.add_argument(
        "--mode", "-m",
        type=str,
        choices=["people", "vehicle", "retail", "detect", "track"],
        default="people",
        help="Application mode"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="YOLO model (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)"
    )
    
    parser.add_argument(
        "--confidence", "-cf",
        type=float,
        default=None,
        help="Detection confidence threshold (0-1)"
    )
    
    parser.add_argument(
        "--show", "-d",
        action="store_true",
        help="Display output in window"
    )
    
    parser.add_argument(
        "--save", "-sv",
        action="store_true",
        help="Save output video"
    )
    
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Save statistics to CSV"
    )
    
    parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Show/save heatmap (retail mode only)"
    )
    
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="output",
        help="Output directory for saved files"
    )
    
    return parser.parse_args()


def get_video_source(source: str):
    """Get video capture from source."""
    # Check if webcam index
    if source.isdigit():
        source = int(source)
        print(f"[Source] Opening webcam {source}")
    else:
        if not os.path.exists(source):
            print(f"[Error] Video file not found: {source}")
            sys.exit(1)
        print(f"[Source] Opening video file: {source}")
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print("[Error] Failed to open video source")
        sys.exit(1)
    
    return cap


def main():
    """Main function."""
    args = parse_args()
    
    print("=" * 60)
    print("Object Detection + Tracking System")
    print("=" * 60)
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line args
    detector_config = config.get("detector", {})
    if args.model:
        detector_config["model"] = args.model
    if args.confidence:
        detector_config["confidence_threshold"] = args.confidence
    
    # Determine target classes based on mode
    target_classes = None
    if args.mode == "people":
        target_classes = detector_config.get("target_classes", {}).get("people", [0])
    elif args.mode == "vehicle":
        target_classes = detector_config.get("target_classes", {}).get("vehicles", [2, 3, 5, 7])
    
    # Initialize detector
    print(f"\n[Init] Mode: {args.mode.upper()}")
    detector = YOLODetector(
        model_path=detector_config.get("model", "yolov8n.pt"),
        confidence_threshold=detector_config.get("confidence_threshold", 0.5),
        iou_threshold=detector_config.get("iou_threshold", 0.45),
        target_classes=target_classes,
        device=detector_config.get("device", "auto")
    )
    
    # Initialize tracker
    tracker_config = config.get("tracker", {})
    tracker = DeepSORTTracker(
        max_age=tracker_config.get("max_age", 30),
        n_init=tracker_config.get("n_init", 3),
        max_iou_distance=tracker_config.get("max_iou_distance", 0.7),
        max_cosine_distance=tracker_config.get("max_cosine_distance", 0.3),
        embedder=tracker_config.get("embedder", "mobilenet")
    )
    
    # Initialize application based on mode
    app = None
    if args.mode == "people":
        counter_config = config.get("people_counter", {})
        app = PeopleCounter(
            line_start=tuple(counter_config.get("line_start", [0.0, 0.5])),
            line_end=tuple(counter_config.get("line_end", [1.0, 0.5])),
            direction=counter_config.get("direction", "horizontal")
        )
    elif args.mode == "vehicle":
        vehicle_config = config.get("vehicle_tracker", {})
        app = VehicleTracker(
            roi_points=vehicle_config.get("roi"),
            speed_estimation=vehicle_config.get("speed_estimation", False)
        )
    elif args.mode == "retail":
        retail_config = config.get("retail_analytics", {})
        app = RetailAnalytics(
            zones=retail_config.get("zones"),
            dwell_threshold=retail_config.get("dwell_threshold", 5.0),
            generate_heatmap=args.heatmap or retail_config.get("generate_heatmap", True)
        )
    
    # Open video source
    cap = get_video_source(args.source)
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    
    print(f"[Video] Resolution: {frame_width}x{frame_height} @ {fps} FPS")
    
    # Setup output
    video_writer = None
    if args.save:
        ensure_dir(args.output_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(args.output_dir, f"{args.mode}_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"[Output] Saving video to: {output_path}")
    
    # FPS counter
    fps_counter = FPSCounter()
    
    # Statistics recording
    stats_history = []
    
    print("\n[Running] Press 'q' to quit, 'r' to reset, 's' to save snapshot")
    print("-" * 60)
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                # Loop video file
                if not str(args.source).isdigit():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            
            frame_count += 1
            
            # Detection
            bboxes, confidences, class_ids = detector.detect_for_tracker(frame)
            
            # Tracking
            tracks = tracker.update(frame, bboxes, confidences, class_ids)
            
            # Draw tracks
            output_frame = draw_tracks(
                frame,
                tracks,
                tracker.get_all_track_histories(),
                show_trails=True
            )
            
            # Application-specific processing
            if app:
                if args.mode == "people":
                    count_in, count_out, current = app.update(tracks, frame)
                    output_frame = app.draw(output_frame)
                    
                    if frame_count % 30 == 0:
                        stats_history.append({
                            "frame": frame_count,
                            "timestamp": datetime.now().isoformat(),
                            "count_in": count_in,
                            "count_out": count_out,
                            "current": current
                        })
                
                elif args.mode == "vehicle":
                    total, by_type = app.update(tracks, frame)
                    output_frame = app.draw(output_frame, tracks)
                    
                    if frame_count % 30 == 0:
                        stats_history.append({
                            "frame": frame_count,
                            "timestamp": datetime.now().isoformat(),
                            "total": total,
                            **by_type
                        })
                
                elif args.mode == "retail":
                    metrics = app.update(tracks, frame)
                    output_frame = app.draw(
                        output_frame, 
                        show_heatmap=args.heatmap,
                        show_paths=True
                    )
                    
                    if frame_count % 30 == 0:
                        stats_history.append({
                            "frame": frame_count,
                            "timestamp": datetime.now().isoformat(),
                            "active_customers": metrics["active_customers"],
                            "total_visitors": metrics["total_visitors"]
                        })
            
            # Draw FPS
            current_fps = fps_counter.update()
            cv2.putText(output_frame, f"FPS: {current_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Save frame
            if video_writer:
                video_writer.write(output_frame)
            
            # Display
            if args.show:
                cv2.imshow("Object Detection + Tracking", output_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n[Exit] User quit")
                    break
                elif key == ord('r'):
                    if app:
                        app.reset()
                    tracker.reset()
                    print("[Reset] Application reset")
                elif key == ord('s'):
                    snapshot_path = os.path.join(args.output_dir, f"snapshot_{frame_count}.jpg")
                    ensure_dir(args.output_dir)
                    cv2.imwrite(snapshot_path, output_frame)
                    print(f"[Snapshot] Saved: {snapshot_path}")
    
    except KeyboardInterrupt:
        print("\n[Exit] Keyboard interrupt")
    
    finally:
        # Cleanup
        cap.release()
        
        if video_writer:
            video_writer.release()
            print(f"[Output] Video saved")
        
        if args.show:
            cv2.destroyAllWindows()
        
        # Save statistics
        if args.save_csv and stats_history:
            ensure_dir(args.output_dir)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = os.path.join(args.output_dir, f"{args.mode}_stats_{timestamp}.csv")
            df = pd.DataFrame(stats_history)
            df.to_csv(csv_path, index=False)
            print(f"[Output] Statistics saved: {csv_path}")
        
        # Save heatmap (retail mode)
        if args.mode == "retail" and args.heatmap and app:
            heatmap = app.get_heatmap_image()
            if heatmap is not None:
                ensure_dir(args.output_dir)
                heatmap_path = os.path.join(args.output_dir, f"heatmap_{timestamp}.jpg")
                cv2.imwrite(heatmap_path, heatmap)
                print(f"[Output] Heatmap saved: {heatmap_path}")
        
        # Print final stats
        if app:
            print("\n" + "=" * 60)
            print("Final Statistics:")
            print("-" * 60)
            
            if args.mode == "people":
                stats = app.get_stats()
                print(f"  Total In:  {stats['total_in']}")
                print(f"  Total Out: {stats['total_out']}")
                print(f"  Net Flow:  {stats['net_flow']}")
                print(f"  Peak:      {stats['peak_count']}")
            
            elif args.mode == "vehicle":
                stats = app.get_stats()
                print(f"  Total Vehicles: {stats['total_vehicles']}")
                print(f"    Cars:       {stats['cars']}")
                print(f"    Trucks:     {stats['trucks']}")
                print(f"    Buses:      {stats['buses']}")
                print(f"    Motorcycles:{stats['motorcycles']}")
            
            elif args.mode == "retail":
                metrics = app.get_current_metrics()
                print(f"  Total Visitors: {metrics['total_visitors']}")
                for zone, zone_stats in metrics["zones"].items():
                    print(f"  Zone '{zone}':")
                    print(f"    Visitors:       {zone_stats['visitors']}")
                    print(f"    Avg Dwell Time: {zone_stats['avg_dwell_time']:.1f}s")
        
        print("=" * 60)
        print("Done!")


if __name__ == "__main__":
    main()
