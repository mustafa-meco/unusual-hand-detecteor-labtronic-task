"""Video capture module for reading frames from various sources.

Supports file input, RTSP streams, and webcam capture with error handling
and Frame object creation.
"""

import cv2
import time
import logging
from pathlib import Path
from typing import Optional, Union, Tuple, Generator
from datetime import datetime
import numpy as np

from ..models.entities import Frame, VideoSource, SourceType
from ..utils.logging import setup_logging

logger = setup_logging().logger


class VideoCapture:
    """OpenCV-based video capture wrapper with enhanced error handling."""
    
    def __init__(self, source: Union[str, int, VideoSource]):
        """Initialize video capture.
        
        Args:
            source: Video source (file path, RTSP URL, webcam index, or VideoSource object)
        """
        self.source = source
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened = False
        self.frame_count = 0
        self.total_frames = 0
        self.fps = 0.0
        self.resolution = (0, 0)
        self.source_id = ""
        
        # Parse source
        if isinstance(source, VideoSource):
            self.source_uri = source.source_uri
            self.source_id = source.source_id
        else:
            self.source_uri = str(source)
            self.source_id = f"source_{id(source)}"
        
        logger.info(f"VideoCapture initialized with source: {self.source_uri}")
    
    def open(self) -> bool:
        """Open the video source.
        
        Returns:
            bool: True if successfully opened
        """
        try:
            # Handle different source types
            if isinstance(self.source_uri, str):
                if self.source_uri.isdigit():
                    # Webcam index
                    cap_source = int(self.source_uri)
                elif self.source_uri.startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
                    # Network stream
                    cap_source = self.source_uri
                else:
                    # File path
                    if not Path(self.source_uri).exists():
                        logger.error(f"Video file not found: {self.source_uri}")
                        return False
                    cap_source = self.source_uri
            else:
                cap_source = self.source_uri
            
            # Create VideoCapture object
            self.cap = cv2.VideoCapture(cap_source)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {self.source_uri}")
                return False
            
            # Get video properties
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.resolution = (width, height)
            
            # Validate properties
            if self.fps <= 0:
                self.fps = 30.0  # Default for streams without FPS info
                logger.warning(f"Invalid FPS detected, using default: {self.fps}")
            
            if width <= 0 or height <= 0:
                logger.error(f"Invalid resolution: {width}x{height}")
                return False
            
            self.is_opened = True
            logger.info(f"Video opened successfully:")
            logger.info(f"  - Resolution: {width}x{height}")
            logger.info(f"  - FPS: {self.fps}")
            logger.info(f"  - Total frames: {self.total_frames if self.total_frames > 0 else 'Unknown (stream)'}")
            
            return True
            
        except Exception as e:
            logger.error(f"Exception while opening video source: {e}")
            return False
    
    def read_frame(self) -> Optional[Frame]:
        """Read next frame from video source.
        
        Returns:
            Optional[Frame]: Frame object or None if no more frames
        """
        if not self.is_opened or self.cap is None:
            logger.error("Video source not opened")
            return None
        
        try:
            ret, image = self.cap.read()
            
            if not ret or image is None:
                logger.debug("End of video stream or read error")
                return None
            
            # Validate image
            if len(image.shape) != 3 or image.shape[2] != 3:
                logger.error(f"Invalid image format: {image.shape}")
                return None
            
            # Ensure correct data type
            if image.dtype != np.uint8:
                image = image.astype(np.uint8)
            
            # Create Frame object
            frame = Frame(
                frame_number=self.frame_count,
                timestamp=datetime.now(),
                image=image,
                source_id=self.source_id,
                resolution=self.resolution
            )
            
            self.frame_count += 1
            
            return frame
            
        except cv2.error as e:
            logger.error(f"OpenCV error while reading frame: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error while reading frame: {e}")
            return None
    
    def read_frames(self) -> Generator[Frame, None, None]:
        """Generator that yields frames until end of stream.
        
        Yields:
            Frame: Video frames
        """
        while True:
            frame = self.read_frame()
            if frame is None:
                break
            yield frame
    
    def seek_frame(self, frame_number: int) -> bool:
        """Seek to specific frame number (files only).
        
        Args:
            frame_number: Target frame number
            
        Returns:
            bool: True if seek successful
        """
        if not self.is_opened or self.cap is None:
            return False
        
        if self.total_frames <= 0:
            logger.warning("Seek not supported for streams")
            return False
        
        try:
            if 0 <= frame_number < self.total_frames:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                self.frame_count = frame_number
                return True
            else:
                logger.error(f"Frame {frame_number} out of range [0, {self.total_frames})")
                return False
                
        except Exception as e:
            logger.error(f"Error seeking to frame {frame_number}: {e}")
            return False
    
    def get_current_position(self) -> dict:
        """Get current playback position information.
        
        Returns:
            dict: Position information
        """
        if not self.is_opened or self.cap is None:
            return {}
        
        try:
            current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            current_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            
            return {
                'frame_number': current_frame,
                'timestamp_ms': current_ms,
                'total_frames': self.total_frames,
                'progress': current_frame / max(self.total_frames, 1) if self.total_frames > 0 else 0.0
            }
            
        except Exception as e:
            logger.error(f"Error getting position: {e}")
            return {}
    
    def set_resolution(self, width: int, height: int) -> bool:
        """Set capture resolution (webcam only).
        
        Args:
            width: Target width
            height: Target height
            
        Returns:
            bool: True if resolution set successfully
        """
        if not self.is_opened or self.cap is None:
            return False
        
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            # Verify the change
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            self.resolution = (actual_width, actual_height)
            
            if actual_width != width or actual_height != height:
                logger.warning(f"Requested {width}x{height}, got {actual_width}x{actual_height}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error setting resolution: {e}")
            return False
    
    def set_fps(self, fps: float) -> bool:
        """Set capture FPS (webcam only).
        
        Args:
            fps: Target FPS
            
        Returns:
            bool: True if FPS set successfully
        """
        if not self.is_opened or self.cap is None:
            return False
        
        try:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            if abs(actual_fps - fps) > 1.0:
                logger.warning(f"Requested {fps} FPS, got {actual_fps} FPS")
            
            self.fps = actual_fps
            return True
            
        except Exception as e:
            logger.error(f"Error setting FPS: {e}")
            return False
    
    def get_properties(self) -> dict:
        """Get all video properties.
        
        Returns:
            dict: Video properties
        """
        if not self.is_opened or self.cap is None:
            return {}
        
        try:
            return {
                'source_uri': self.source_uri,
                'source_id': self.source_id,
                'fps': self.fps,
                'resolution': self.resolution,
                'total_frames': self.total_frames,
                'current_frame': self.frame_count,
                'fourcc': int(self.cap.get(cv2.CAP_PROP_FOURCC)),
                'backend': self.cap.getBackendName(),
                'is_color': bool(self.cap.get(cv2.CAP_PROP_FORMAT))
            }
            
        except Exception as e:
            logger.error(f"Error getting properties: {e}")
            return {}
    
    @property
    def width(self) -> int:
        """Get video width."""
        return self.resolution[0]
    
    @property
    def height(self) -> int:
        """Get video height."""
        return self.resolution[1]
    
    def release(self):
        """Release video capture resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.is_opened = False
        logger.info(f"VideoCapture released for source: {self.source_uri}")
    
    def __enter__(self):
        """Context manager entry."""
        if not self.open():
            raise RuntimeError(f"Failed to open video source: {self.source_uri}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
    
    def __del__(self):
        """Destructor to ensure resources are released."""
        if hasattr(self, 'cap') and self.cap is not None:
            self.release()


class VideoWriter:
    """Enhanced video writer for saving processed frames."""
    
    def __init__(self, 
                 output_path: str,
                 fps: float,
                 resolution: Tuple[int, int],
                 codec: str = 'mp4v'):
        """Initialize video writer.
        
        Args:
            output_path: Output video file path
            fps: Output video FPS
            resolution: Output resolution (width, height)
            codec: Video codec fourcc
        """
        self.output_path = output_path
        self.fps = fps
        self.resolution = resolution
        self.codec = codec
        
        self.writer: Optional[cv2.VideoWriter] = None
        self.is_opened = False
        self.frame_count = 0
        
        logger.info(f"VideoWriter initialized: {output_path} @ {fps}fps {resolution}")
    
    def open(self) -> bool:
        """Open the video writer.
        
        Returns:
            bool: True if successfully opened
        """
        try:
            # Ensure output directory exists
            Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Create VideoWriter
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                self.fps,
                self.resolution
            )
            
            if not self.writer.isOpened():
                logger.error(f"Failed to open video writer: {self.output_path}")
                return False
            
            self.is_opened = True
            logger.info(f"Video writer opened successfully: {self.output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error opening video writer: {e}")
            return False
    
    def write_frame(self, frame: Union[Frame, np.ndarray]) -> bool:
        """Write a frame to the output video.
        
        Args:
            frame: Frame object or numpy array to write
            
        Returns:
            bool: True if frame written successfully
        """
        if not self.is_opened or self.writer is None:
            logger.error("Video writer not opened")
            return False
        
        try:
            # Extract image data
            if isinstance(frame, Frame):
                image = frame.image
            else:
                image = frame
            
            # Validate image
            if image.shape[:2] != (self.resolution[1], self.resolution[0]):
                logger.error(f"Frame resolution {image.shape[:2]} doesn't match writer resolution {self.resolution}")
                return False
            
            # Write frame
            self.writer.write(image)
            self.frame_count += 1
            
            return True
            
        except Exception as e:
            logger.error(f"Error writing frame: {e}")
            return False
    
    def release(self):
        """Release video writer resources."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        
        self.is_opened = False
        logger.info(f"VideoWriter released: {self.output_path} ({self.frame_count} frames)")
    
    def __enter__(self):
        """Context manager entry."""
        if not self.open():
            raise RuntimeError(f"Failed to open video writer: {self.output_path}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
    
    def __del__(self):
        """Destructor to ensure resources are released."""
        if hasattr(self, 'writer') and self.writer is not None:
            self.release()


def create_test_video(output_path: str, 
                     duration: float = 5.0,
                     fps: float = 30.0,
                     resolution: Tuple[int, int] = (640, 480)) -> bool:
    """Create a test video with moving colored rectangles.
    
    Args:
        output_path: Output video file path
        duration: Video duration in seconds
        fps: Video frame rate
        resolution: Video resolution
        
    Returns:
        bool: True if test video created successfully
    """
    
    try:
        total_frames = int(duration * fps)
        width, height = resolution
        
        with VideoWriter(output_path, fps, resolution) as writer:
            for frame_num in range(total_frames):
                # Create a test frame with moving colored rectangles
                image = np.zeros((height, width, 3), dtype=np.uint8)
                
                # Background gradient
                for y in range(height):
                    image[y, :, 0] = int(255 * (y / height))  # Blue gradient
                
                # Moving rectangle
                rect_size = 50
                x_pos = int((width - rect_size) * (frame_num / total_frames))
                y_pos = height // 2 - rect_size // 2
                
                cv2.rectangle(image, 
                            (x_pos, y_pos), 
                            (x_pos + rect_size, y_pos + rect_size),
                            (0, 255, 0), -1)  # Green rectangle
                
                # Frame number text
                cv2.putText(image, f"Frame {frame_num}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                writer.write_frame(image)
        
        logger.info(f"Test video created: {output_path} ({total_frames} frames)")
        return True
        
    except Exception as e:
        logger.error(f"Error creating test video: {e}")
        return False
