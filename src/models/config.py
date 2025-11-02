"""Configuration loader for the unusual object detection system.

Loads and validates YAML configuration files with hardware-specific settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import yaml


@dataclass
class SystemConfig:
    """System-level configuration."""
    device: str = "auto"  # auto, cuda, cpu
    batch_size: int = 1
    num_workers: int = 2
    memory_limit_mb: int = 100


@dataclass  
class PersonDetectorConfig:
    """Person detection module configuration."""
    model_path: str = "models/yolov8n-person.onnx"
    confidence_threshold: float = 0.5
    person_height_min: int = 50
    person_height_max: int = 150
    nms_threshold: float = 0.4


@dataclass
class PoseEstimatorConfig:
    """Pose estimation module configuration."""
    model_complexity: int = 1  # 0, 1, 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    wrist_keypoints: List[int] = field(default_factory=lambda: [15, 16])


@dataclass
class HandCropperConfig:
    """Hand cropping module configuration."""
    expansion_factor: float = 1.5
    target_size: Tuple[int, int] = (128, 128)
    heuristic_width_ratio: float = 0.2


@dataclass
class EnhancerConfig:
    """Temporal enhancement module configuration."""
    buffer_size: int = 5
    upscale_factor: float = 2.0
    method: str = "bicubic"
    latency_budget_ms: float = 2.0


@dataclass
class ObjectnessClassifierConfig:
    """Objectness classification module configuration."""
    model_path: str = "models/mobilenetv3-objectness.onnx"
    threshold: float = 0.7


@dataclass
class ObjectClassifierConfig:
    """Object classification module configuration."""
    model_path: str = "models/mobilenetv3-classifier.onnx"
    threshold: float = 0.7
    classes: List[str] = field(default_factory=lambda: ["phone", "bag", "cup", "umbrella"])


@dataclass
class NoveltyDetectorConfig:
    """Novelty detection module configuration."""
    model_path: str = "models/novelty-svm.pkl"
    weirdness_threshold: float = 0.7
    mahalanobis_fallback: bool = True


@dataclass
class TrackerConfig:
    """Tracking module configuration."""
    algorithm: str = "sort"  # bytetrack, sort
    max_disappeared: int = 30  # Frames before track deletion
    min_hits: int = 3          # Hits required for track confirmation
    iou_threshold: float = 0.3 # IoU threshold for track association


@dataclass
class VisualizerConfig:
    """Visualization module configuration."""
    person_color: Tuple[int, int, int] = (0, 255, 0)  # Green
    hand_color: Tuple[int, int, int] = (255, 0, 0)    # Blue
    object_color: Tuple[int, int, int] = (0, 255, 255)  # Yellow
    unusual_color: Tuple[int, int, int] = (0, 0, 255)   # Red
    font_scale: float = 0.6
    thickness: int = 2
    show_fps: bool = True
    show_confidence: bool = True


@dataclass
class LoggingConfig:
    """Logging configuration."""
    format: str = "json"  # json, csv
    level: str = "INFO"
    max_file_size_mb: int = 100
    backup_count: int = 5
    privacy_safe: bool = True


@dataclass
class PerformanceConfig:
    """Performance tuning configuration."""
    target_fps: int = 10
    max_latency_ms: int = 200
    profile_modules: bool = False
    skip_frames: int = 0


@dataclass
class Config:
    """Complete system configuration."""
    
    # Module configurations
    system: SystemConfig = field(default_factory=SystemConfig)
    person_detector: PersonDetectorConfig = field(default_factory=PersonDetectorConfig)
    pose_estimator: PoseEstimatorConfig = field(default_factory=PoseEstimatorConfig)
    hand_cropper: HandCropperConfig = field(default_factory=HandCropperConfig)
    enhancer: EnhancerConfig = field(default_factory=EnhancerConfig)
    objectness_classifier: ObjectnessClassifierConfig = field(default_factory=ObjectnessClassifierConfig)
    object_classifier: ObjectClassifierConfig = field(default_factory=ObjectClassifierConfig)
    novelty_detector: NoveltyDetectorConfig = field(default_factory=NoveltyDetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    visualizer: VisualizerConfig = field(default_factory=VisualizerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    
    def validate(self) -> None:
        """Validate configuration values."""
        # System validation
        if self.system.device not in ["auto", "cuda", "cpu"]:
            raise ValueError("Device must be 'auto', 'cuda', or 'cpu'")
        
        if self.system.batch_size < 1:
            raise ValueError("Batch size must be >= 1")
        
        # Person detector validation
        if not (0.0 <= self.person_detector.confidence_threshold <= 1.0):
            raise ValueError("Person detector confidence threshold must be between 0.0 and 1.0")
        
        if self.person_detector.person_height_min >= self.person_detector.person_height_max:
            raise ValueError("Person height min must be less than max")
        
        # Pose estimator validation
        if self.pose_estimator.model_complexity not in [0, 1, 2]:
            raise ValueError("Pose estimator model complexity must be 0, 1, or 2")
        
        # Hand cropper validation
        if self.hand_cropper.expansion_factor <= 0:
            raise ValueError("Hand cropper expansion factor must be positive")
        
        # Enhancer validation
        if self.enhancer.buffer_size < 1:
            raise ValueError("Enhancer buffer size must be >= 1")
        
        if self.enhancer.method not in ["bicubic", "bilinear", "nearest"]:
            raise ValueError("Enhancer method must be 'bicubic', 'bilinear', or 'nearest'")
        
        # Classification thresholds
        if not (0.0 <= self.objectness_classifier.threshold <= 1.0):
            raise ValueError("Objectness classifier threshold must be between 0.0 and 1.0")
        
        if not (0.0 <= self.object_classifier.threshold <= 1.0):
            raise ValueError("Object classifier threshold must be between 0.0 and 1.0")
        
        # Novelty detector validation
        if not (0.0 <= self.novelty_detector.weirdness_threshold <= 1.0):
            raise ValueError("Novelty detector weirdness threshold must be between 0.0 and 1.0")
        
        # Tracker validation
        if self.tracker.algorithm not in ["bytetrack", "sort"]:
            raise ValueError("Tracker algorithm must be 'bytetrack' or 'sort'")
        
        # Logging validation
        if self.logging.format not in ["json", "csv"]:
            raise ValueError("Logging format must be 'json' or 'csv'")
        
        if self.logging.level not in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            raise ValueError("Logging level must be DEBUG, INFO, WARNING, or ERROR")
        
        # Performance validation  
        if self.performance.target_fps <= 0:
            raise ValueError("Target FPS must be positive")
        
        if self.performance.max_latency_ms <= 0:
            raise ValueError("Max latency must be positive")
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_file, 'r') as f:
            config_data = yaml.safe_load(f)
        
        if config_data is None:
            config_data = {}
        
        # Create config instance with defaults
        config = cls()
        
        # Update with loaded values
        config._update_from_dict(config_data)
        
        # Validate the configuration
        config.validate()
        
        return config
    
    def _update_from_dict(self, config_data: Dict[str, Any]) -> None:
        """Update configuration from dictionary."""
        
        # Helper function to update nested dataclass
        def update_dataclass(target_obj: Any, source_dict: Dict[str, Any]) -> None:
            for key, value in source_dict.items():
                if hasattr(target_obj, key):
                    current_value = getattr(target_obj, key)
                    if isinstance(current_value, (list, tuple)) and isinstance(value, list):
                        # Handle list/tuple conversion
                        if isinstance(current_value, tuple):
                            setattr(target_obj, key, tuple(value))
                        else:
                            setattr(target_obj, key, value)
                    else:
                        setattr(target_obj, key, value)
        
        # Update each section
        for section_name, section_data in config_data.items():
            if hasattr(self, section_name) and isinstance(section_data, dict):
                section_obj = getattr(self, section_name)
                update_dataclass(section_obj, section_data)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        result = {}
        
        for field_name in self.__dataclass_fields__:
            field_value = getattr(self, field_name)
            if hasattr(field_value, '__dataclass_fields__'):
                # Convert dataclass to dict
                result[field_name] = {
                    sub_field: getattr(field_value, sub_field) 
                    for sub_field in field_value.__dataclass_fields__
                }
            else:
                result[field_name] = field_value
        
        return result


def load_config(config_path: str = "configs/default.yaml") -> Config:
    """Load configuration from file with fallback to default.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        Config: Validated configuration object
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If configuration is invalid
    """
    return Config.from_yaml(config_path)


def get_device_config(device_name: str) -> str:
    """Get appropriate config file for device.
    
    Args:
        device_name: Device identifier ('jetson_nx', 'rtx2060', or 'default')
        
    Returns:
        str: Path to configuration file
    """
    config_files = {
        "jetson_nx": "configs/jetson_nx.yaml",
        "rtx2060": "configs/rtx2060.yaml", 
        "default": "configs/default.yaml"
    }
    
    return config_files.get(device_name, "configs/default.yaml")
