"""Debug CLI for interactive pipeline development and parameter tuning.

Run the pipeline in debug mode with visualization windows for each module,
allowing real-time parameter adjustment and performance profiling.

Enhanced Features:
- Automatic display scaling (fits any screen)
- Interactive controls (pause, step, toggle debug)
- Performance profiling (per-module timing)
- Comprehensive statistics tracking
"""

import argparse
import sys
import signal
import time
from pathlib import Path
from typing import Optional, Dict, List
from collections import defaultdict, deque

import cv2
import numpy as np

from ..models.config import load_config
from ..models.entities import Frame
from ..models.hand_analyzer import HandAnalyzer
from ..pipeline import (
    VideoCapture, PersonDetector, Tracker, PoseEstimator, 
    HandCropper, Enhancer, ObjectnessClassifier, Visualizer
)
from ..utils.logging import setup_logging
from ..utils.debug_visualizer import (
    get_debug_visualizer,
    PersonDetectorDebugger,
    TrackerDebugger,
    PoseEstimatorDebugger,
    HandCropperDebugger
)

logger = setup_logging().logger


class WindowScaler:
    """Scale windows to fit display."""
    
    def __init__(self, max_width: int = 1280, max_height: int = 720):
        self.max_width = max_width
        self.max_height = max_height
    
    def scale_frame(self, frame: np.ndarray) -> np.ndarray:
        """Scale frame to fit max dimensions while maintaining aspect ratio."""
        h, w = frame.shape[:2]
        
        if w <= self.max_width and h <= self.max_height:
            return frame
        
        scale = min(self.max_width / w, self.max_height / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


class ModuleTimer:
    """Track timing for pipeline modules."""
    
    def __init__(self):
        self.timings = defaultdict(list)
        self.context_module = None
        self.context_start = None
    
    def start(self, module_name: str):
        """Start timing a module."""
        self.context_module = module_name
        self.context_start = time.perf_counter()
    
    def stop(self):
        """Stop timing current module."""
        if self.context_module:
            elapsed_ms = (time.perf_counter() - self.context_start) * 1000
            self.timings[self.context_module].append(elapsed_ms)
            self.context_module = None
    
    def get_stats(self, module_name: str) -> Dict:
        """Get statistics for a module."""
        times = self.timings.get(module_name, [])
        if not times:
            return {}
        
        return {
            'avg_ms': np.mean(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'std_ms': np.std(times)
        }
    
    def print_summary(self):
        """Print performance summary."""
        print("\n" + "="*60)
        print("PERFORMANCE SUMMARY")
        print("="*60)
        for module in sorted(self.timings.keys()):
            stats = self.get_stats(module)
            if stats:
                print(f"{module:20s}: {stats['avg_ms']:6.2f}ms (±{stats['std_ms']:5.2f}ms) "
                      f"[{stats['min_ms']:6.2f} - {stats['max_ms']:6.2f}]")


class FPSCounter:
    """Rolling average FPS counter."""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.last_time = time.time()
    
    def update(self) -> float:
        """Update FPS and return current value."""
        current_time = time.time()
        elapsed = current_time - self.last_time
        self.frame_times.append(elapsed)
        self.last_time = current_time
        
        if len(self.frame_times) > 0:
            avg_time = sum(self.frame_times) / len(self.frame_times)
            return 1.0 / avg_time if avg_time > 0 else 0.0
        return 0.0


class DebugPipeline:
    """Detection pipeline with advanced debugging capabilities."""
    
    def __init__(self, config_path: str, enable_all_debuggers: bool = True,
                 display_width: int = 1280, display_height: int = 720):
        """Initialize debug pipeline.
        
        Args:
            config_path: Path to configuration file
            enable_all_debuggers: Enable all debug visualizers
            display_width: Maximum display width for scaling
            display_height: Maximum display height for scaling
        """
        # Load configuration
        self.config = load_config(config_path)
        
        # Enhanced features
        self.scaler = WindowScaler(display_width, display_height)
        self.timer = ModuleTimer()
        self.fps_counter = FPSCounter()
        
        # State tracking
        self.paused = False
        self.show_debug_windows = True
        self.total_persons = 0
        self.total_hands = 0
        self.total_objects = 0
        
        # Initialize debug visualizer
        self.debug_viz = get_debug_visualizer(enable=True)
        
        # Initialize pipeline modules
        self.video_capture = None
        self.person_detector = PersonDetector(
            model_path=self.config.person_detector.model_path,
            confidence_threshold=self.config.person_detector.confidence_threshold,
            min_height=self.config.person_detector.person_height_min,
            max_height=self.config.person_detector.person_height_max,
            nms_threshold=self.config.person_detector.nms_threshold,
            device=self.config.system.device
        )
        self.tracker = Tracker(
            max_disappeared=self.config.tracker.max_disappeared,
            min_hits=self.config.tracker.min_hits,
            iou_threshold=self.config.tracker.iou_threshold
        )
        self.pose_estimator = PoseEstimator()
        self.hand_cropper = HandCropper()
        self.enhancer = Enhancer()
        
        # Hand object detection (Phase 1b - NEW)
        self.hand_analyzer = HandAnalyzer(
            config_path='configs/hand_analysis.yaml',
            debug=True  # Enable debug mode for visualizations
        )
        logger.info("HandAnalyzer initialized in debug mode")
        
        # Keep objectness classifier for backward compatibility
        self.objectness_classifier = ObjectnessClassifier()
        self.visualizer = Visualizer()
        
        # Initialize module debuggers
        if enable_all_debuggers:
            try:
                self.person_detector_debugger = PersonDetectorDebugger(self.debug_viz)
                logger.info("PersonDetectorDebugger initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize PersonDetectorDebugger: {e}")
                self.person_detector_debugger = None
            
            try:
                self.tracker_debugger = TrackerDebugger(self.debug_viz)
                logger.info("TrackerDebugger initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize TrackerDebugger: {e}")
                self.tracker_debugger = None
            
            try:
                self.pose_debugger = PoseEstimatorDebugger(self.debug_viz)
                logger.info("PoseEstimatorDebugger initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize PoseEstimatorDebugger: {e}")
                self.pose_debugger = None
            
            try:
                self.hand_cropper_debugger = HandCropperDebugger(self.debug_viz)
                logger.info("HandCropperDebugger initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize HandCropperDebugger: {e}")
                self.hand_cropper_debugger = None
        else:
            self.person_detector_debugger = None
            self.tracker_debugger = None
            self.pose_debugger = None
            self.hand_cropper_debugger = None
        
        # Pipeline state
        self.running = False
        self.frame_count = 0
        
        logger.info("Debug pipeline initialized with all visualizers")
    
    def setup_video_source(self, input_source: str):
        """Setup video input source."""
        try:
            if input_source.isdigit():
                camera_id = int(input_source)
                self.video_capture = VideoCapture(source=camera_id)
                logger.info(f"Using camera source: {camera_id}")
            else:
                video_path = Path(input_source)
                if not video_path.exists():
                    raise FileNotFoundError(f"Video file not found: {input_source}")
                
                self.video_capture = VideoCapture(source=str(video_path))
                logger.info(f"Using video file: {input_source}")
            
            # Open video source
            if not self.video_capture.open():
                raise RuntimeError(f"Failed to open video source: {input_source}")
            
            # Get video properties
            fps = self.video_capture.fps
            width = self.video_capture.width
            height = self.video_capture.height
            logger.info(f"Video properties: {width}x{height} @ {fps:.1f} FPS")
            
        except Exception as e:
            logger.error(f"Failed to setup video source: {e}")
            raise
    
    def process_frame_with_debug(self, frame: Frame, frame_number: int) -> np.ndarray:
        """Process frame through pipeline with debug visualization.
        
        Args:
            frame: Input frame
            frame_number: Frame number
            
        Returns:
            np.ndarray: Final visualization with HUD overlay
        """
        stats = {
            'persons': 0,
            'hands': 0,
            'objects': 0
        }
        
        # 1. Person Detection
        self.timer.start('person_detection')
        detections = self.person_detector.detect_persons(frame)
        self.timer.stop()
        stats['persons'] = len(detections)
        self.total_persons += len(detections)
        
        if self.person_detector_debugger and self.show_debug_windows:
            self.person_detector_debugger.visualize_detections(
                frame.image, detections, None, 
                self.timer.get_stats('person_detection').get('avg_ms', 0)
            )
        
        # 2. Tracking
        self.timer.start('tracking')
        tracked_detections = self.tracker.update_tracks(detections, frame_number)
        self.timer.stop()
        
        if self.tracker_debugger and self.show_debug_windows:
            self.tracker_debugger.visualize_tracking(
                frame.image, tracked_detections, self.tracker.tracks,
                self.timer.get_stats('tracking').get('avg_ms', 0)
            )
        
        # 3. Pose Estimation
        self.timer.start('pose_estimation')
        detections_with_hands = self.pose_estimator.process_detections(tracked_detections, frame)
        self.timer.stop()
        
        if self.pose_debugger and self.show_debug_windows:
            self.pose_debugger.visualize_pose(
                frame.image, detections_with_hands,
                self.timer.get_stats('pose_estimation').get('avg_ms', 0)
            )
        
        # 4. Hand Cropping
        self.timer.start('hand_cropping')
        detections_with_crops = self.hand_cropper.crop_hand_regions(detections_with_hands, frame.image)
        self.timer.stop()
        
        if self.hand_cropper_debugger and self.show_debug_windows:
            self.hand_cropper_debugger.visualize_hand_crops(
                frame.image, detections_with_crops, frame_number,
                self.timer.get_stats('hand_cropping').get('avg_ms', 0)
            )
        
        # 5. Enhancement
        self.timer.start('enhancement')
        detections_enhanced = self.enhancer.enhance_hand_regions(detections_with_crops, frame_number)
        self.timer.stop()
        
        # 6. Hand Object Detection
        self.timer.start('hand_analysis')
        detections_analyzed = self.analyze_hand_objects_debug(detections_enhanced, frame.image)
        self.timer.stop()
        
        # Count hands and objects
        for detection in detections_analyzed:
            hand_regions = getattr(detection, 'hand_regions', [])
            for hand_region in hand_regions:
                stats['hands'] += 1
                self.total_hands += 1
                if getattr(hand_region, 'is_holding_object', False):
                    stats['objects'] += 1
                    self.total_objects += 1
        
        # 7. Final Visualization
        output_frame = self.visualizer.render_detections(frame.image, detections_analyzed)
        
        # Add HUD overlay
        self.add_hud_overlay(output_frame, stats)
        
        return output_frame
    
    def analyze_hand_objects_debug(self, detections, frame: np.ndarray):
        """Analyze hand regions with HandAnalyzer in debug mode.
        
        Similar to DetectionPipeline.analyze_hand_objects() but with debug output.
        Displays individual hand crops with detection results in separate windows.
        
        Args:
            detections: Person detections with hand crops
            frame: Original frame (BGR format)
            
        Returns:
            List[PersonDetection]: Detections with hand analysis results
        """
        
        if not detections:
            return []
        
        hand_count = 0
        object_count = 0
        hand_visualizations = []  # Store visualizations for grid display
        
        for detection in detections:
            # Get hand regions from detection
            hand_regions = getattr(detection, 'hand_regions', [])
            
            for hand_region in hand_regions:
                # Check if hand crop exists
                crop_image = getattr(hand_region, 'crop_image', None)
                crop_success = getattr(hand_region, 'crop_success', False)
                
                if not crop_success or crop_image is None:
                    continue
                
                hand_count += 1
                
                # Analyze hand for objects using the already-cropped image
                # We pass the crop_image as frame and a bbox that covers the whole crop
                # This avoids re-cropping and ensures only the hand region is analyzed
                h, w = crop_image.shape[:2]
                bbox = (0, 0, w, h)
                
                # Analyze hand for objects
                try:
                    result = self.hand_analyzer.analyze(crop_image, bbox)
                    
                    # Store analysis results
                    setattr(hand_region, 'is_holding_object', result.is_holding_object)
                    setattr(hand_region, 'object_confidence', result.confidence)
                    setattr(hand_region, 'analysis_metrics', result.metrics)
                    
                    if result.is_holding_object:
                        object_count += 1
                        logger.debug(f"Hand {hand_count}: Object detected! Confidence: {result.confidence:.3f}")
                        logger.debug(f"  Metrics: hist_diff={result.metrics.get('histogram_diff', 0):.3f}, "
                                   f"contour={result.metrics.get('contour_complexity', 0):.3f}, "
                                   f"moment={result.metrics.get('moment_deviation', 0):.3f}")
                    
                    # Debug visualization: create hand crop visualization
                    from ..utils.visualization import create_hand_crop_visualization
                    
                    hand_viz = create_hand_crop_visualization(
                        crop_image,
                        result.is_holding_object,
                        result.confidence,
                        result.metrics,
                        size=(200, 200)
                    )
                    hand_visualizations.append((hand_count, hand_viz))
                    
                    # Show 4-quadrant debug image if available
                    if result.debug_image is not None:
                        debug_window_name = f"Hand Analysis Detail {hand_count}"
                        cv2.imshow(debug_window_name, result.debug_image)
                    
                except Exception as e:
                    logger.warning(f"Hand analysis failed for hand {hand_count}: {e}")
                    setattr(hand_region, 'is_holding_object', False)
                    setattr(hand_region, 'object_confidence', 0.0)
                    setattr(hand_region, 'analysis_metrics', {})
        
        # Create grid visualization of all hands
        if hand_visualizations:
            from ..utils.visualization import create_hand_grid_visualization
            
            # Prepare data for grid
            grid_data = []
            for hand_num, hand_viz in hand_visualizations:
                # Extract data from visualization (we already created it, just add to grid)
                grid_data.append((hand_viz, False, 0.0, {}))  # Dummy data, we use pre-rendered viz
            
            # For now, just show individual windows
            for hand_num, hand_viz in hand_visualizations:
                window_name = f"Hand {hand_num}"
                cv2.imshow(window_name, hand_viz)
        
        if hand_count > 0:
            logger.debug(f"Analyzed {hand_count} hands, found {object_count} with objects ({object_count/hand_count*100:.1f}%)")
        
        return detections
    
    def add_hud_overlay(self, frame: np.ndarray, stats: Dict):
        """Add heads-up display with metrics."""
        fps = self.fps_counter.update()
        
        # Semi-transparent overlay
        overlay = frame.copy()
        h, w = frame.shape[:2]
        
        # Top-left info box
        box_h = 180
        box_w = 280
        cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Add text
        y_offset = 25
        text_color = (0, 255, 255)
        
        cv2.putText(frame, f'FPS: {fps:.1f}', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        y_offset += 30
        cv2.putText(frame, f'Frame: {self.frame_count}', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_offset += 25
        cv2.putText(frame, f'Persons: {stats["persons"]} ({self.total_persons})', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        y_offset += 25
        cv2.putText(frame, f'Hands: {stats["hands"]} ({self.total_hands})', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        y_offset += 25
        cv2.putText(frame, f'Objects: {stats["objects"]} ({self.total_objects})', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        y_offset += 30
        cv2.putText(frame, 'Controls:', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        y_offset += 20
        cv2.putText(frame, 'SPACE=Pause d=Debug s=Shot', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        # Pause indicator
        if self.paused:
            cv2.putText(frame, 'PAUSED', (w - 150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    
    def run(self, input_source: str, max_frames: Optional[int] = None):
        """Run debug pipeline with enhanced controls.
        
        Args:
            input_source: Video input source
            max_frames: Maximum frames to process
        """
        try:
            # Setup video source
            self.setup_video_source(input_source)
            
            # Load models
            self.person_detector.load_model()
            
            self.running = True
            self.frame_count = 0
            
            logger.info("="*60)
            logger.info("ENHANCED DEBUG MODE")
            logger.info("="*60)
            logger.info("Controls:")
            logger.info("  SPACE - Pause/Resume")
            logger.info("  d     - Toggle debug windows")
            logger.info("  s     - Save screenshot")
            logger.info("  q/ESC - Quit")
            logger.info("="*60)
            
            # Main processing loop
            while self.running:
                if not self.paused:
                    # Read frame
                    frame = self.video_capture.read_frame()
                    if frame is None:
                        logger.info("End of video reached")
                        break
                    
                    self.frame_count += 1
                    
                    # Process frame with debug visualization
                    output_frame = self.process_frame_with_debug(frame, self.frame_count)
                    
                    # Scale for display
                    display_frame = self.scaler.scale_frame(output_frame)
                    
                    # Show main output
                    cv2.imshow('Enhanced Debug Pipeline', display_frame)
                    
                    # Progress
                    if self.frame_count % 30 == 0:
                        logger.info(f"Frame {self.frame_count} - "
                                  f"Persons: {self.total_persons}, "
                                  f"Hands: {self.total_hands}, "
                                  f"Objects: {self.total_objects}")
                    
                    # Check max frames
                    if max_frames and self.frame_count >= max_frames:
                        logger.info(f"Reached max frames: {max_frames}")
                        break
                
                # Handle keys
                key = cv2.waitKey(1 if not self.paused else 0) & 0xFF
                
                if key == ord('q') or key == 27:
                    logger.info("User quit")
                    break
                elif key == ord(' '):
                    self.paused = not self.paused
                    logger.info(f"{'Paused' if self.paused else 'Resumed'}")
                elif key == ord('d'):
                    self.show_debug_windows = not self.show_debug_windows
                    logger.info(f"Debug windows: {'ON' if self.show_debug_windows else 'OFF'}")
                    if not self.show_debug_windows:
                        # Close all debug windows
                        cv2.destroyAllWindows()
                        cv2.namedWindow('Enhanced Debug Pipeline')
                elif key == ord('s') and hasattr(self, 'output_frame'):
                    screenshot_path = f"debug_screenshot_frame_{self.frame_count:06d}.jpg"
                    cv2.imwrite(screenshot_path, output_frame)
                    logger.info(f"Screenshot saved: {screenshot_path}")
            
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Error in debug pipeline: {e}", exc_info=True)
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources and print summary."""
        if self.video_capture:
            self.video_capture.release()
        
        if self.pose_estimator:
            self.pose_estimator.close()
        
        if hasattr(self, 'debug_viz'):
            self.debug_viz.close_all()
        
        cv2.destroyAllWindows()
        
        # Print comprehensive summary
        logger.info("\n" + "="*60)
        logger.info("ENHANCED DEBUG SUMMARY")
        logger.info("="*60)
        logger.info(f"Total Frames Processed: {self.frame_count}")
        logger.info(f"Total Persons Detected: {self.total_persons}")
        logger.info(f"Total Hands Found: {self.total_hands}")
        logger.info(f"Total Objects Detected: {self.total_objects}")
        logger.info("")
        
        # Print performance summary from ModuleTimer
        self.timer.print_summary()
        
        logger.info("="*60)
        logger.info("Debug pipeline cleanup completed")


def signal_handler(signum, frame):
    """Handle interrupt signals gracefully."""
    logger.info(f"Received signal {signum}, shutting down...")
    sys.exit(0)


def main():
    """Main debug CLI entry point."""
    
    # Setup signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description="Debug mode for unusual object detection pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Debug Mode Features:
  - Real-time parameter tuning with trackbars
  - Per-module visualization windows
  - Performance profiling and timing
  - Automatic display scaling (fits any screen)
  - Interactive controls (pause, toggle debug, screenshot)
  - Comprehensive statistics tracking

Controls:
  SPACE - Pause/Resume processing
  d     - Toggle debug windows
  s     - Save screenshot
  q/ESC - Quit debug session

Examples:
  # Debug with video file
  python -m src.cli.debug --input video.mp4
  
  # Debug with camera
  python -m src.cli.debug --input 0
  
  # Debug specific number of frames
  python -m src.cli.debug --input video.mp4 --max-frames 100
  
  # Custom display size
  python -m src.cli.debug --input video.mp4 --width 1280 --height 720
  
  # Use custom config
  python -m src.cli.debug --input video.mp4 --config configs/rtx2060.yaml
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input video file path or camera index (0, 1, etc.)'
    )
    
    parser.add_argument(
        '--config', '-c',
        default='configs/default.yaml',
        help='Configuration file path (default: configs/default.yaml)'
    )
    
    parser.add_argument(
        '--max-frames',
        type=int,
        help='Maximum number of frames to process (for testing)'
    )
    
    parser.add_argument(
        '--width',
        type=int,
        default=1280,
        help='Max display width for scaling (default: 1280)'
    )
    
    parser.add_argument(
        '--height',
        type=int,
        default=720,
        help='Max display height for scaling (default: 720)'
    )
    
    parser.add_argument(
        '--module', '-m',
        choices=['all', 'detector', 'tracker', 'pose', 'hands'],
        default='all',
        help='Which modules to debug (default: all)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logger.setLevel('DEBUG')
    
    # Create and run debug pipeline
    try:
        logger.info("="*60)
        logger.info("DEBUG MODE - Interactive Pipeline Development")
        logger.info("="*60)
        
        pipeline = DebugPipeline(
            config_path=args.config,
            enable_all_debuggers=(args.module == 'all'),
            display_width=args.width,
            display_height=args.height
        )
        
        pipeline.run(
            input_source=args.input,
            max_frames=args.max_frames
        )
        
    except Exception as e:
        logger.error(f"Debug pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
