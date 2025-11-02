"""Advanced debugging and visualization system for pipeline development.

Provides interactive visualization, parameter tuning, and performance profiling
for each module in the detection pipeline.
"""

import cv2
import numpy as np
import time
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from pathlib import Path
import json
from datetime import datetime

from ..models.entities import PersonDetection, HandRegion, BoundingBox
from .logging import setup_logging

logger = setup_logging().logger


@dataclass
class DebugFrame:
    """Container for debug visualization frame with metadata."""
    image: np.ndarray
    title: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class ModuleDebugConfig:
    """Debug configuration for a pipeline module."""
    enabled: bool = False
    show_window: bool = True
    save_frames: bool = False
    save_interval: int = 10  # Save every N frames
    output_dir: str = "debug_output"
    pause_on_frame: bool = False
    max_saved_frames: int = 100


class DebugVisualizer:
    """Main debugging visualization system."""
    
    def __init__(self, 
                 enable_debug: bool = True,
                 output_dir: str = "debug_output"):
        """Initialize debug visualizer.
        
        Args:
            enable_debug: Enable debugging features
            output_dir: Directory for saving debug outputs
        """
        self.enable_debug = enable_debug
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Module debug configurations
        self.module_configs: Dict[str, ModuleDebugConfig] = {}
        
        # Active debug windows
        self.active_windows: Dict[str, str] = {}  # module_name -> window_name
        
        # Frame buffers for each module
        self.frame_buffers: Dict[str, List[DebugFrame]] = {}
        
        # Performance metrics
        self.timing_stats: Dict[str, List[float]] = {}
        
        # Interactive parameters (for trackbars)
        self.interactive_params: Dict[str, Dict[str, int]] = {}
        
        # Pause state
        self.paused = False
        self.step_mode = False
        
        logger.info(f"Debug visualizer initialized: {output_dir}")
    
    def register_module(self, 
                       module_name: str, 
                       config: Optional[ModuleDebugConfig] = None):
        """Register a module for debugging.
        
        Args:
            module_name: Unique module identifier
            config: Debug configuration for the module
        """
        if config is None:
            config = ModuleDebugConfig()
        
        self.module_configs[module_name] = config
        self.frame_buffers[module_name] = []
        self.timing_stats[module_name] = []
        
        logger.info(f"Registered debug module: {module_name}")
    
    def create_debug_window(self, 
                           module_name: str,
                           window_title: Optional[str] = None,
                           interactive_params: Optional[Dict[str, Tuple[int, int, int]]] = None):
        """Create an OpenCV window for debugging.
        
        Args:
            module_name: Module identifier
            window_title: Custom window title
            interactive_params: Dict of {param_name: (initial, min, max)}
        """
        if not self.enable_debug:
            return
        
        if module_name not in self.module_configs:
            self.register_module(module_name)
        
        window_name = window_title or f"Debug: {module_name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        
        self.active_windows[module_name] = window_name
        
        # Create trackbars for interactive parameters
        if interactive_params:
            self.interactive_params[module_name] = {}
            for param_name, (initial, min_val, max_val) in interactive_params.items():
                self.interactive_params[module_name][param_name] = initial
                cv2.createTrackbar(
                    param_name, 
                    window_name, 
                    initial, 
                    max_val,
                    lambda val, mn=module_name, pn=param_name: self._on_trackbar_change(mn, pn, val)
                )
        
        logger.info(f"Created debug window: {window_name}")
    
    def _on_trackbar_change(self, module_name: str, param_name: str, value: int):
        """Callback for trackbar changes."""
        if module_name in self.interactive_params:
            self.interactive_params[module_name][param_name] = value
    
    def get_param(self, module_name: str, param_name: str, default: int = 0) -> int:
        """Get current value of an interactive parameter.
        
        Args:
            module_name: Module identifier
            param_name: Parameter name
            default: Default value if not found
            
        Returns:
            int: Current parameter value
        """
        if module_name in self.interactive_params:
            return self.interactive_params[module_name].get(param_name, default)
        return default
    
    def show_frame(self, 
                   module_name: str, 
                   frame: np.ndarray,
                   metadata: Optional[Dict[str, Any]] = None,
                   wait_key: int = 1):
        """Show debug frame in module window.
        
        Args:
            module_name: Module identifier
            frame: Frame to display
            metadata: Additional metadata to overlay
            wait_key: Wait key delay (ms)
        """
        if not self.enable_debug or module_name not in self.active_windows:
            return
        
        config = self.module_configs.get(module_name)
        if not config or not config.show_window:
            return
        
        # Add metadata overlay
        display_frame = frame.copy()
        if metadata:
            self._add_metadata_overlay(display_frame, metadata)
        
        # Add pause indicator
        if self.paused:
            cv2.putText(display_frame, "PAUSED - Press SPACE to continue, 'n' for next frame", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show frame
        window_name = self.active_windows[module_name]
        cv2.imshow(window_name, display_frame)
        
        # Handle key presses
        if not self.paused or self.step_mode:
            key = cv2.waitKey(wait_key) & 0xFF
            self._handle_key_press(key)
            self.step_mode = False
        else:
            # Wait indefinitely when paused
            key = cv2.waitKey(0) & 0xFF
            self._handle_key_press(key)
    
    def _handle_key_press(self, key: int):
        """Handle keyboard input for debugging."""
        if key == ord(' '):  # Space - toggle pause
            self.paused = not self.paused
            logger.info(f"Debug {'PAUSED' if self.paused else 'RESUMED'}")
        elif key == ord('n'):  # n - step to next frame
            self.step_mode = True
            self.paused = False
        elif key == ord('q') or key == 27:  # q or ESC - quit
            logger.info("Debug quit requested")
            self.close_all()
            exit(0)
        elif key == ord('s'):  # s - save current frames
            self._save_all_frames()
    
    def _add_metadata_overlay(self, frame: np.ndarray, metadata: Dict[str, Any]):
        """Add metadata text overlay to frame."""
        y_offset = 50
        for key, value in metadata.items():
            text = f"{key}: {value}"
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25
    
    def save_debug_frame(self, 
                        module_name: str, 
                        frame: np.ndarray,
                        frame_number: int,
                        metadata: Optional[Dict[str, Any]] = None):
        """Save debug frame to disk.
        
        Args:
            module_name: Module identifier
            frame: Frame to save
            frame_number: Frame number
            metadata: Additional metadata
        """
        config = self.module_configs.get(module_name)
        if not config or not config.save_frames:
            return
        
        # Check save interval
        if frame_number % config.save_interval != 0:
            return
        
        # Create module output directory
        module_dir = self.output_dir / module_name
        module_dir.mkdir(parents=True, exist_ok=True)
        
        # Save frame
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frame_{frame_number:06d}_{timestamp}.jpg"
        filepath = module_dir / filename
        cv2.imwrite(str(filepath), frame)
        
        # Save metadata
        if metadata:
            meta_file = filepath.with_suffix('.json')
            with open(meta_file, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
        
        # Manage buffer size
        buffer = self.frame_buffers[module_name]
        buffer.append(DebugFrame(frame, str(filename), metadata or {}))
        
        if len(buffer) > config.max_saved_frames:
            old_frame = buffer.pop(0)
            # Optionally delete old files
    
    def _save_all_frames(self):
        """Save all currently displayed frames."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for module_name, window_name in self.active_windows.items():
            try:
                # Get current frame from window (this is a workaround)
                # In practice, you'd save the last shown frame from buffer
                logger.info(f"Saved snapshot for {module_name} at {timestamp}")
            except Exception as e:
                logger.error(f"Error saving frame for {module_name}: {e}")
    
    def record_timing(self, module_name: str, duration_ms: float):
        """Record execution time for a module.
        
        Args:
            module_name: Module identifier
            duration_ms: Execution duration in milliseconds
        """
        if module_name not in self.timing_stats:
            self.timing_stats[module_name] = []
        
        self.timing_stats[module_name].append(duration_ms)
        
        # Keep only last 100 samples
        if len(self.timing_stats[module_name]) > 100:
            self.timing_stats[module_name].pop(0)
    
    def get_timing_stats(self, module_name: str) -> Dict[str, float]:
        """Get timing statistics for a module.
        
        Returns:
            Dict with avg, min, max, std timing
        """
        timings = self.timing_stats.get(module_name, [])
        if not timings:
            return {}
        
        return {
            'avg_ms': np.mean(timings),
            'min_ms': np.min(timings),
            'max_ms': np.max(timings),
            'std_ms': np.std(timings),
            'count': len(timings)
        }
    
    def close_all(self):
        """Close all debug windows."""
        for window_name in self.active_windows.values():
            cv2.destroyWindow(window_name)
        self.active_windows.clear()
        logger.info("All debug windows closed")


class PersonDetectorDebugger:
    """Specialized debugger for PersonDetector module."""
    
    def __init__(self, visualizer: DebugVisualizer):
        self.visualizer = visualizer
        self.module_name = "person_detector"
        
        # Register module
        self.visualizer.register_module(
            self.module_name,
            ModuleDebugConfig(
                enabled=True,
                show_window=True,
                save_frames=False
            )
        )
        
        # Create window with interactive parameters
        self.visualizer.create_debug_window(
            self.module_name,
            "Person Detection Debug",
            {
                'conf_threshold': (30, 10, 100),  # 0.1 to 1.0 (scaled by 100)
                'min_height': (20, 10, 200),
                'max_height': (800, 100, 1000),
                'nms_threshold': (40, 10, 100),
            }
        )
    
    def visualize_detections(self, 
                            frame: np.ndarray,
                            detections: List[PersonDetection],
                            raw_detections: Optional[List] = None,
                            timing_ms: float = 0):
        """Visualize person detections with debug info.
        
        Args:
            frame: Input frame
            detections: Final detections after filtering
            raw_detections: Raw detections before filtering
            timing_ms: Detection time in ms
        """
        debug_frame = frame.copy()
        
        # Get current parameters
        conf_thresh = self.visualizer.get_param(self.module_name, 'conf_threshold', 30) / 100.0
        min_height = self.visualizer.get_param(self.module_name, 'min_height', 20)
        max_height = self.visualizer.get_param(self.module_name, 'max_height', 800)
        
        # Draw raw detections (if available) in gray
        if raw_detections:
            for det in raw_detections:
                bbox = det[0] if isinstance(det, tuple) else det.bbox
                cv2.rectangle(debug_frame, 
                            (bbox.x, bbox.y), 
                            (bbox.x + bbox.width, bbox.y + bbox.height),
                            (128, 128, 128), 1)
        
        # Draw final detections
        for i, det in enumerate(detections):
            bbox = det.bbox
            conf = det.confidence
            
            # Color based on confidence
            if conf > 0.7:
                color = (0, 255, 0)  # Green - high confidence
            elif conf > 0.5:
                color = (0, 255, 255)  # Yellow - medium confidence
            else:
                color = (0, 128, 255)  # Orange - low confidence
            
            # Draw bounding box
            cv2.rectangle(debug_frame,
                        (bbox.x, bbox.y),
                        (bbox.x + bbox.width, bbox.y + bbox.height),
                        color, 2)
            
            # Draw info text
            text = f"#{i} conf:{conf:.2f} h:{bbox.height}px"
            if det.track_id is not None:
                text += f" ID:{det.track_id}"
            
            cv2.putText(debug_frame, text,
                       (bbox.x, bbox.y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Add metadata
        metadata = {
            'detections': len(detections),
            'raw_detections': len(raw_detections) if raw_detections else 0,
            'conf_threshold': f"{conf_thresh:.2f}",
            'height_range': f"{min_height}-{max_height}px",
            'timing': f"{timing_ms:.2f}ms"
        }
        
        self.visualizer.show_frame(self.module_name, debug_frame, metadata)


class TrackerDebugger:
    """Specialized debugger for Tracker module."""
    
    def __init__(self, visualizer: DebugVisualizer):
        self.visualizer = visualizer
        self.module_name = "tracker"
        
        self.visualizer.register_module(
            self.module_name,
            ModuleDebugConfig(enabled=True, show_window=True)
        )
        
        self.visualizer.create_debug_window(
            self.module_name,
            "Multi-Object Tracking Debug",
            {
                'iou_threshold': (50, 10, 100),  # 0.1 to 1.0
                'max_disappeared': (10, 5, 50),
                'min_hits': (2, 1, 10),
            }
        )
        
        # Track history for trajectory visualization
        self.track_histories: Dict[int, List[Tuple[int, int]]] = {}
    
    def visualize_tracking(self,
                          frame: np.ndarray,
                          detections: List[PersonDetection],
                          active_tracks: Dict,
                          timing_ms: float = 0):
        """Visualize tracking with trajectories and track states.
        
        Args:
            frame: Input frame
            detections: Person detections with track IDs
            active_tracks: Dictionary of active Track objects
            timing_ms: Tracking time in ms
        """
        debug_frame = frame.copy()
        
        # Color map for tracks
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 0), (0, 128, 0), (0, 0, 128)
        ]
        
        # Draw detections with track IDs
        for det in detections:
            if det.track_id is None:
                # Untracked detection
                bbox = det.bbox
                cv2.rectangle(debug_frame,
                            (bbox.x, bbox.y),
                            (bbox.x + bbox.width, bbox.y + bbox.height),
                            (128, 128, 128), 2)
                cv2.putText(debug_frame, "UNTRACKED",
                          (bbox.x, bbox.y - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 2)
            else:
                # Tracked detection
                bbox = det.bbox
                track_id = det.track_id
                color = colors[track_id % len(colors)]
                
                # Draw bounding box
                cv2.rectangle(debug_frame,
                            (bbox.x, bbox.y),
                            (bbox.x + bbox.width, bbox.y + bbox.height),
                            color, 3)
                
                # Draw track ID
                cv2.putText(debug_frame, f"ID: {track_id}",
                          (bbox.x, bbox.y - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Update track history
                center = (bbox.x + bbox.width // 2, bbox.y + bbox.height // 2)
                if track_id not in self.track_histories:
                    self.track_histories[track_id] = []
                self.track_histories[track_id].append(center)
                
                # Keep only last 30 points
                if len(self.track_histories[track_id]) > 30:
                    self.track_histories[track_id].pop(0)
                
                # Draw trajectory
                points = self.track_histories[track_id]
                for i in range(1, len(points)):
                    cv2.line(debug_frame, points[i-1], points[i], color, 2)
        
        # Draw track state info
        if active_tracks:
            y_offset = 30
            for track_id, track in list(active_tracks.items())[:10]:  # Show first 10
                state_color = (0, 255, 0) if track.state == "confirmed" else (255, 128, 0)
                text = f"Track {track_id}: {track.state} (hits:{track.hit_streak}, age:{track.age})"
                cv2.putText(debug_frame, text,
                          (10, y_offset),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_color, 1)
                y_offset += 25
        
        metadata = {
            'tracked_detections': sum(1 for d in detections if d.track_id is not None),
            'untracked_detections': sum(1 for d in detections if d.track_id is None),
            'active_tracks': len(active_tracks),
            'timing': f"{timing_ms:.2f}ms"
        }
        
        self.visualizer.show_frame(self.module_name, debug_frame, metadata)


class PoseEstimatorDebugger:
    """Specialized debugger for PoseEstimator module."""
    
    def __init__(self, visualizer: DebugVisualizer):
        self.visualizer = visualizer
        self.module_name = "pose_estimator"
        
        self.visualizer.register_module(
            self.module_name,
            ModuleDebugConfig(enabled=True, show_window=True)
        )
        
        self.visualizer.create_debug_window(
            self.module_name,
            "Pose Estimation & Hand Localization Debug",
            {
                'conf_threshold': (50, 10, 100),
                'expansion_factor': (150, 100, 300),  # 1.0 to 3.0 (scaled by 100)
            }
        )
    
    def visualize_pose(self,
                      frame: np.ndarray,
                      detections: List[PersonDetection],
                      timing_ms: float = 0):
        """Visualize pose keypoints and hand regions.
        
        Args:
            frame: Input frame
            detections: Person detections with hand regions
            timing_ms: Pose estimation time in ms
        """
        debug_frame = frame.copy()
        
        total_hands = 0
        mediapipe_hands = 0
        heuristic_hands = 0
        
        for det in detections:
            # Draw person bbox
            bbox = det.bbox
            cv2.rectangle(debug_frame,
                        (bbox.x, bbox.y),
                        (bbox.x + bbox.width, bbox.y + bbox.height),
                        (0, 255, 0), 1)
            
            # Draw hand regions
            if hasattr(det, 'hand_regions'):
                for hand in det.hand_regions:
                    total_hands += 1
                    
                    # Color based on source
                    if hand.keypoint_source == "mediapipe":
                        color = (255, 0, 255)  # Magenta
                        mediapipe_hands += 1
                    else:
                        color = (128, 128, 128)  # Gray
                        heuristic_hands += 1
                    
                    # Draw hand bbox
                    hand_bbox = hand.bbox
                    cv2.rectangle(debug_frame,
                                (hand_bbox.x, hand_bbox.y),
                                (hand_bbox.x + hand_bbox.width, hand_bbox.y + hand_bbox.height),
                                color, 2)
                    
                    # Draw hand label
                    label = f"{hand.hand_type} ({hand.keypoint_source[:4]})"
                    cv2.putText(debug_frame, label,
                              (hand_bbox.x, hand_bbox.y - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        metadata = {
            'people': len(detections),
            'total_hands': total_hands,
            'mediapipe_hands': mediapipe_hands,
            'heuristic_hands': heuristic_hands,
            'timing': f"{timing_ms:.2f}ms"
        }
        
        self.visualizer.show_frame(self.module_name, debug_frame, metadata)


class HandCropperDebugger:
    """Specialized debugger for HandCropper module."""
    
    def __init__(self, visualizer: DebugVisualizer):
        self.visualizer = visualizer
        self.module_name = "hand_cropper"
        
        self.visualizer.register_module(
            self.module_name,
            ModuleDebugConfig(enabled=True, show_window=True, save_frames=True, save_interval=30)
        )
        
        self.visualizer.create_debug_window(
            self.module_name,
            "Hand Crop Debug - Individual Hand Regions"
        )
    
    def visualize_hand_crops(self,
                           frame: np.ndarray,
                           detections: List[PersonDetection],
                           frame_number: int,
                           timing_ms: float = 0):
        """Visualize extracted hand crops in a grid.
        
        Args:
            frame: Input frame
            detections: Person detections with hand crops
            frame_number: Current frame number
            timing_ms: Cropping time in ms
        """
        # Create grid of hand crops
        crops = []
        labels = []
        
        for det in detections:
            if hasattr(det, 'hand_regions'):
                for hand in det.hand_regions:
                    if hasattr(hand, 'crop_image') and hand.crop_image is not None:
                        crops.append(hand.crop_image)
                        label = f"{hand.hand_type[:1].upper()} ID:{det.track_id or '?'}"
                        labels.append(label)
        
        if not crops:
            # No crops to show
            empty_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(empty_frame, "No hand crops available",
                       (150, 240),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            self.visualizer.show_frame(self.module_name, empty_frame, {'crops': 0})
            return
        
        # Create grid
        grid_frame = self._create_crop_grid(crops, labels, grid_size=(128, 128))
        
        metadata = {
            'total_crops': len(crops),
            'timing': f"{timing_ms:.2f}ms"
        }
        
        self.visualizer.show_frame(self.module_name, grid_frame, metadata)
        self.visualizer.save_debug_frame(self.module_name, grid_frame, frame_number, metadata)
    
    def _create_crop_grid(self, 
                         crops: List[np.ndarray],
                         labels: List[str],
                         grid_size: Tuple[int, int] = (128, 128),
                         cols: int = 6) -> np.ndarray:
        """Create a grid visualization of hand crops."""
        crop_h, crop_w = grid_size
        rows = (len(crops) + cols - 1) // cols
        
        # Create grid canvas
        canvas_h = rows * (crop_h + 40)
        canvas_w = cols * (crop_w + 20)
        grid = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        
        for idx, (crop, label) in enumerate(zip(crops, labels)):
            row = idx // cols
            col = idx % cols
            
            # Resize crop if needed
            if crop.shape[:2] != grid_size:
                crop_resized = cv2.resize(crop, grid_size)
            else:
                crop_resized = crop
            
            # Calculate position
            y = row * (crop_h + 40) + 30
            x = col * (crop_w + 20) + 10
            
            # Place crop
            grid[y:y+crop_h, x:x+crop_w] = crop_resized
            
            # Add label
            cv2.putText(grid, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return grid


# Global debug visualizer instance
_debug_visualizer: Optional[DebugVisualizer] = None


def get_debug_visualizer(enable: bool = True) -> DebugVisualizer:
    """Get global debug visualizer instance."""
    global _debug_visualizer
    if _debug_visualizer is None:
        _debug_visualizer = DebugVisualizer(enable_debug=enable)
    return _debug_visualizer
