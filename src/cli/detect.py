"""CLI entry point for real-time unusual object detection.

Provides command-line interface for processing video files or camera streams
with person detection, hand tracking, and object detection capabilities.
"""

import argparse
import sys
import logging
import signal
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..models.config import load_config
from ..models.entities import Frame
from ..models.hand_analyzer import HandAnalyzer
from ..pipeline import (
    VideoCapture, PersonDetector, Tracker, PoseEstimator, 
    HandCropper, Enhancer, ObjectnessClassifier, Visualizer
)
from ..pipeline.decision_layer import DecisionLayer
from ..utils.logging import setup_logging
from ..utils.event_logger import EventLogger
# from ..utils.metrics import get_metrics_tracker  # Optional for now

logger = setup_logging().logger

class DetectionPipeline:
    """Main detection pipeline orchestrator."""
    
    def __init__(self, config_path: str, enable_logging: bool = False, 
                 log_path: str = 'logs/detection_events.json',
                 log_format: str = 'json'):
        """Initialize detection pipeline.
        
        Args:
            config_path: Path to configuration file
            enable_logging: Enable event logging for unusual objects
            log_path: Path for event log file
            log_format: Event log format ('json' or 'csv')
        """
        
        # Load configuration
        self.config = load_config(config_path)
        
        # Initialize pipeline modules with configuration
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
            debug=False  # Set to True for debug output
        )
        logger.info("HandAnalyzer initialized")
        
        # Keep objectness classifier for backward compatibility (may be removed later)
        self.objectness_classifier = ObjectnessClassifier()
        self.visualizer = Visualizer()
        
        # US3: Decision layer and event logging
        self.decision_layer = DecisionLayer(enable_event_creation=enable_logging)
        self.event_logger = None
        if enable_logging:
            self.event_logger = EventLogger(
                log_path=log_path,
                format=log_format
            )
            logger.info(f"Event logging enabled: {log_path} ({log_format})")
        
        # Metrics tracking (optional)
        self.metrics = None  # get_metrics_tracker()  # Optional for now
        
        # Pipeline state
        self.running = False
        self.frame_count = 0
        self.unusual_event_count = 0
        
        logger.info("Detection pipeline initialized")
    
    def setup_video_source(self, input_source: str):
        """Setup video input source.
        
        Args:
            input_source: Video file path or camera index
        """
        
        try:
            # Determine if input is a file or camera
            if input_source.isdigit():
                # Camera index
                camera_id = int(input_source)
                self.video_capture = VideoCapture(source=camera_id)
                logger.info(f"Using camera source: {camera_id}")
                
                # Open the camera source
                if not self.video_capture.open():
                    raise RuntimeError(f"Failed to open camera source: {camera_id}")
            else:
                # Video file
                video_path = Path(input_source)
                if not video_path.exists():
                    raise FileNotFoundError(f"Video file not found: {input_source}")
                
                self.video_capture = VideoCapture(source=str(video_path))
                logger.info(f"Using video file: {input_source}")
            
            # Open the video source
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
    
    def setup_output(self, output_path: Optional[str] = None):
        """Setup video output if specified.
        
        Args:
            output_path: Output video file path (optional)
        """
        
        self.output_writer = None
        
        if output_path:
            try:
                # Create output writer
                from ..pipeline.video_capture import VideoWriter
                
                self.output_writer = VideoWriter(
                    output_path,
                    fps=self.video_capture.fps,
                    resolution=(self.video_capture.width, self.video_capture.height)
                )
                
                # Open the output writer
                if not self.output_writer.open():
                    raise RuntimeError(f"Failed to open output writer: {output_path}")
                
                logger.info(f"Output will be saved to: {output_path}")
                
            except Exception as e:
                logger.error(f"Failed to setup video output: {e}")
                raise
    
    def analyze_hand_objects(self, detections, frame: np.ndarray):
        """Analyze hand regions for object presence using HandAnalyzer.
        
        Uses HandAnalyzer to detect if hands are holding objects.
        Bridges between hand cropping and object classification.
        
        Args:
            detections: Person detections with hand crops
            frame: Original frame (BGR format)
            
        Returns:
            List[PersonDetection]: Detections with hand analysis results
        """
        
        if not detections:
            return []
        
        for detection in detections:
            # Get hand regions from detection
            hand_regions = getattr(detection, 'hand_regions', [])
            
            for hand_region in hand_regions:
                # Check if hand crop exists
                crop_image = getattr(hand_region, 'crop_image', None)
                crop_success = getattr(hand_region, 'crop_success', False)
                
                if not crop_success or crop_image is None:
                    # Skip failed crops
                    continue
                
                # Analyze hand for objects using the already-cropped image
                # We pass the crop_image as frame and a bbox that covers the whole crop
                # This avoids re-cropping and ensures only the hand region is analyzed
                h, w = crop_image.shape[:2]
                bbox = (0, 0, w, h)
                
                # Analyze hand for objects
                try:
                    result = self.hand_analyzer.analyze(crop_image, bbox)
                    
                    # Store analysis results in hand region
                    setattr(hand_region, 'is_holding_object', result.is_holding_object)
                    setattr(hand_region, 'object_confidence', result.confidence)
                    setattr(hand_region, 'analysis_metrics', result.metrics)
                    
                    # Update for legacy compatibility (if needed)
                    # This mimics the old ObjectnessClassifier output
                    if hasattr(hand_region, 'objectness_score'):
                        hand_region.objectness_score = result.confidence
                    
                except Exception as e:
                    logger.warning(f"Hand analysis failed for hand region: {e}")
                    # Set default values on failure
                    setattr(hand_region, 'is_holding_object', False)
                    setattr(hand_region, 'object_confidence', 0.0)
                    setattr(hand_region, 'analysis_metrics', {})
        
        return detections
    
    def process_frame(self, frame: Frame, frame_number: int) -> np.ndarray:
        """Process a single frame through the detection pipeline.
        
        Args:
            frame: Input frame object
            frame_number: Frame number
            
        Returns:
            np.ndarray: Processed frame with visualizations
        """
        
        try:
            # Person detection
            detections = self.person_detector.detect_persons(frame)
            
            # Tracking
            tracked_detections = self.tracker.update_tracks(detections, frame_number)
            
            # Pose estimation and hand localization
            detections_with_hands = self.pose_estimator.process_detections(tracked_detections, frame)
            
            # Hand cropping
            detections_with_crops = self.hand_cropper.crop_hand_regions(detections_with_hands, frame.image)
            
            # Image enhancement
            detections_enhanced = self.enhancer.enhance_hand_regions(detections_with_crops, frame_number)
            
            # Hand object detection (Phase 1b - NEW)
            detections_analyzed = self.analyze_hand_objects(detections_enhanced, frame.image)
            
            # Use analyzed detections for downstream processing
            detections_classified = detections_analyzed
            
            # US3: Novelty detection and event creation
            events = self.decision_layer.evaluate_detections(
                detections_classified,
                frame_number,
                frame.timestamp
            )
            
            # Log unusual events
            if events and self.event_logger:
                for event in events:
                    self.event_logger.log_event(event)
                    self.unusual_event_count += 1
            
            # Visualization
            output_frame = self.visualizer.render_detections(frame.image, detections_classified)
            
            return output_frame
            
        except Exception as e:
            logger.error(f"Error processing frame {frame_number}: {e}")
            # Return original frame on error
            return frame.image
    
    def run(self, 
            input_source: str,
            output_path: Optional[str] = None,
            show_output: bool = True,
            max_frames: Optional[int] = None):
        """Run the detection pipeline.
        
        Args:
            input_source: Video input source
            output_path: Optional output video path
            show_output: Whether to display output window
            max_frames: Maximum frames to process (for testing)
        """
        
        try:
            # Setup pipeline
            self.setup_video_source(input_source)
            self.setup_output(output_path)
            
            self.running = True
            self.frame_count = 0
            
            logger.info("Starting detection pipeline...")
            
            # Main processing loop
            while self.running:
                # Read frame
                frame = self.video_capture.read_frame()
                if frame is None:
                    logger.info("End of video reached")
                    break
                
                self.frame_count += 1
                
                # Process frame
                output_frame = self.process_frame(frame, self.frame_count)
                
                # Save to output file
                if self.output_writer:
                    self.output_writer.write_frame(output_frame)
                
                # Display output
                if show_output:
                    cv2.imshow('Unusual Object Detection', output_frame)
                    
                    # Check for quit key
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # 'q' or ESC
                        logger.info("User requested quit")
                        break
                
                # Check frame limit
                if max_frames and self.frame_count >= max_frames:
                    logger.info(f"Reached maximum frame limit: {max_frames}")
                    break
                
                # Log progress periodically
                if self.frame_count % 100 == 0:
                    current_fps = self.visualizer.get_current_fps()
                    logger.info(f"Processed {self.frame_count} frames, current FPS: {current_fps:.1f}")
            
            # Cleanup
            self.cleanup()
            
            # Final statistics
            self.print_final_stats()
            
        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user")
            self.cleanup()
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            self.cleanup()
            raise
    
    def cleanup(self):
        """Cleanup pipeline resources."""
        
        self.running = False
        
        # Flush event logger
        if self.event_logger:
            self.event_logger.close()
        
        if self.video_capture:
            self.video_capture.release()
        
        if hasattr(self, 'output_writer') and self.output_writer:
            self.output_writer.release()
        
        cv2.destroyAllWindows()
        
        # Close pipeline modules
        if hasattr(self.pose_estimator, 'close'):
            self.pose_estimator.close()
        
        # HandAnalyzer is stateless, no cleanup needed
        
        logger.info("Pipeline cleanup completed")
    
    def print_final_stats(self):
        """Print final pipeline statistics."""
        
        logger.info("=== Final Pipeline Statistics ===")
        logger.info(f"Total frames processed: {self.frame_count}")
        
        # Get stats from each module
        visualizer_stats = self.visualizer.get_stats()
        logger.info(f"Average render time: {visualizer_stats['avg_render_time_ms']:.2f}ms")
        logger.info(f"Final FPS: {visualizer_stats['current_fps']:.1f}")
        
        person_detector_stats = self.person_detector.get_stats()
        logger.info(f"Total detections: {person_detector_stats['total_detections']}")
        
        objectness_stats = self.objectness_classifier.get_stats()
        logger.info(f"Total classifications: {objectness_stats['total_classifications']}")
        
        # US3: Unusual object statistics
        if self.event_logger:
            logger.info(f"Unusual objects detected: {self.unusual_event_count}")
            event_logger_stats = self.event_logger.get_stats()
            logger.info(f"Events logged: {event_logger_stats['total_events_logged']}")
            logger.info(f"Log file: {event_logger_stats['log_path']}")


def signal_handler(signum, frame):
    """Handle interrupt signals gracefully."""
    logger.info(f"Received signal {signum}, shutting down...")
    sys.exit(0)


def main():
    """Main CLI entry point."""
    
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description="Real-time unusual object detection system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process video file with default settings
  python -m src.cli.detect --input video.mp4
  
  # Use camera input with custom config
  python -m src.cli.detect --input 0 --config configs/jetson_nx.yaml
  
  # Save output video
  python -m src.cli.detect --input video.mp4 --output results.mp4
  
  # Process without display (headless)
  python -m src.cli.detect --input video.mp4 --output results.mp4 --no-show
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input video file path or camera index (0, 1, etc.)'
    )
    
    parser.add_argument(
        '--output', '-o',
        help='Output video file path (optional)'
    )
    
    parser.add_argument(
        '--config', '-c',
        default='configs/default.yaml',
        help='Configuration file path (default: configs/default.yaml)'
    )
    
    parser.add_argument(
        '--no-show',
        action='store_true',
        help='Disable display window (headless mode)'
    )
    
    parser.add_argument(
        '--max-frames',
        type=int,
        help='Maximum number of frames to process (for testing)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--log-path',
        default='logs/detection_events.json',
        help='Path for event log file (default: logs/detection_events.json)'
    )
    
    parser.add_argument(
        '--log-format',
        choices=['json', 'csv'],
        default='json',
        help='Event log format: json or csv (default: json)'
    )
    
    parser.add_argument(
        '--enable-logging',
        action='store_true',
        help='Enable event logging for unusual objects (US3)'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Setup logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Setup signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Initialize and run pipeline
        pipeline = DetectionPipeline(
            config_path=args.config,
            enable_logging=args.enable_logging,
            log_path=args.log_path,
            log_format=args.log_format
        )
        
        pipeline.run(
            input_source=args.input,
            output_path=args.output,
            show_output=not args.no_show,
            max_frames=args.max_frames
        )
        
        logger.info("Detection pipeline completed successfully")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
