"""Performance metrics tracking for the unusual object detection system.

Provides FPS monitoring, latency tracking, memory usage monitoring,
and CSV export for benchmark results.
"""

import csv
import time
import psutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, TYPE_CHECKING
from collections import deque
import statistics

if TYPE_CHECKING:
    pass  # Forward references will be handled by quotes


class FPSCounter:
    """Rolling average FPS counter."""
    
    def __init__(self, window_size: int = 30):
        """Initialize FPS counter.
        
        Args:
            window_size: Number of frames to average over
        """
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.last_time = time.time()
        self.frame_count = 0
    
    def update(self) -> float:
        """Update with new frame and return current FPS.
        
        Returns:
            float: Current FPS (rolling average)
        """
        current_time = time.time()
        
        if self.frame_count > 0:
            frame_time = current_time - self.last_time
            self.frame_times.append(frame_time)
        
        self.last_time = current_time
        self.frame_count += 1
        
        if len(self.frame_times) == 0:
            return 0.0
        
        avg_frame_time = statistics.mean(self.frame_times)
        return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
    
    def get_fps(self) -> float:
        """Get current FPS without updating."""
        if len(self.frame_times) == 0:
            return 0.0
        
        avg_frame_time = statistics.mean(self.frame_times)
        return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
    
    def reset(self):
        """Reset FPS counter."""
        self.frame_times.clear()
        self.last_time = time.time()
        self.frame_count = 0


class LatencyTracker:
    """Per-module latency tracking."""
    
    def __init__(self, window_size: int = 100):
        """Initialize latency tracker.
        
        Args:
            window_size: Number of measurements to average over
        """
        self.window_size = window_size
        self.module_timings: Dict[str, deque] = {}
        self.active_timers: Dict[str, float] = {}
    
    def start_timer(self, module_name: str):
        """Start timing a module."""
        self.active_timers[module_name] = time.time()
    
    def end_timer(self, module_name: str) -> float:
        """End timing a module and return elapsed time in milliseconds.
        
        Args:
            module_name: Name of the module
            
        Returns:
            float: Elapsed time in milliseconds
        """
        if module_name not in self.active_timers:
            return 0.0
        
        elapsed_time = (time.time() - self.active_timers[module_name]) * 1000  # Convert to ms
        
        # Store timing
        if module_name not in self.module_timings:
            self.module_timings[module_name] = deque(maxlen=self.window_size)
        
        self.module_timings[module_name].append(elapsed_time)
        
        # Clean up
        del self.active_timers[module_name]
        
        return elapsed_time
    
    def get_average_latency(self, module_name: str) -> float:
        """Get average latency for a module in milliseconds."""
        if module_name not in self.module_timings or len(self.module_timings[module_name]) == 0:
            return 0.0
        
        return statistics.mean(self.module_timings[module_name])
    
    def get_total_average_latency(self) -> float:
        """Get total average latency across all modules."""
        total_latency = 0.0
        
        for module_name in self.module_timings:
            total_latency += self.get_average_latency(module_name)
        
        return total_latency
    
    def get_module_stats(self, module_name: str) -> Dict[str, float]:
        """Get detailed statistics for a module."""
        if module_name not in self.module_timings or len(self.module_timings[module_name]) == 0:
            return {
                "avg_ms": 0.0,
                "min_ms": 0.0,
                "max_ms": 0.0,
                "std_ms": 0.0,
                "count": 0
            }
        
        timings = list(self.module_timings[module_name])
        
        return {
            "avg_ms": statistics.mean(timings),
            "min_ms": min(timings),
            "max_ms": max(timings),
            "std_ms": statistics.stdev(timings) if len(timings) > 1 else 0.0,
            "count": len(timings)
        }
    
    def get_all_stats(self) -> Dict[str, Dict[str, float]]:
        """Get statistics for all modules."""
        return {module: self.get_module_stats(module) for module in self.module_timings}


class MemoryMonitor:
    """Memory usage monitoring."""
    
    def __init__(self, process_pid: Optional[int] = None):
        """Initialize memory monitor.
        
        Args:
            process_pid: Process ID to monitor (default: current process)
        """
        self.process = psutil.Process(process_pid)
        self.peak_memory_mb = 0.0
        self.memory_samples = deque(maxlen=100)
    
    def update(self) -> float:
        """Update memory usage and return current usage in MB.
        
        Returns:
            float: Current memory usage in MB
        """
        try:
            memory_info = self.process.memory_info()
            memory_mb = memory_info.rss / (1024 * 1024)  # Convert to MB
            
            self.memory_samples.append(memory_mb)
            self.peak_memory_mb = max(self.peak_memory_mb, memory_mb)
            
            return memory_mb
        
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0.0
    
    def get_current_memory_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.update()
    
    def get_peak_memory_mb(self) -> float:
        """Get peak memory usage in MB."""
        return self.peak_memory_mb
    
    def get_average_memory_mb(self) -> float:
        """Get average memory usage in MB."""
        if len(self.memory_samples) == 0:
            return 0.0
        
        return statistics.mean(self.memory_samples)


class MetricsCollector:
    """Main metrics collection system."""
    
    def __init__(self, 
                 fps_window: int = 30,
                 latency_window: int = 100,
                 auto_update_memory: bool = True):
        """Initialize metrics collector.
        
        Args:
            fps_window: FPS averaging window size
            latency_window: Latency averaging window size
            auto_update_memory: Whether to automatically update memory usage
        """
        self.fps_counter = FPSCounter(fps_window)
        self.latency_tracker = LatencyTracker(latency_window)
        self.memory_monitor = MemoryMonitor()
        
        self.auto_update_memory = auto_update_memory
        self.start_time = time.time()
        
        # Counters
        self.total_frames = 0  
        self.total_people_detected = 0
        self.total_objects_detected = 0
        self.total_unusual_objects = 0
        
        # Memory update thread
        self._memory_thread = None
        self._stop_memory_thread = False
        
        if auto_update_memory:
            self._start_memory_thread()
    
    def _start_memory_thread(self):
        """Start background memory monitoring thread."""
        def update_memory():
            while not self._stop_memory_thread:
                self.memory_monitor.update()
                time.sleep(1.0)  # Update every second
        
        self._memory_thread = threading.Thread(target=update_memory, daemon=True)
        self._memory_thread.start()
    
    def update_frame(self, 
                    people_count: int = 0,
                    objects_count: int = 0,
                    unusual_count: int = 0) -> Dict[str, float]:
        """Update frame metrics.
        
        Args:
            people_count: Number of people detected in frame
            objects_count: Number of objects detected in frame
            unusual_count: Number of unusual objects detected in frame
            
        Returns:
            Dict: Current metrics snapshot
        """
        # Update counters
        self.total_frames += 1
        self.total_people_detected += people_count
        self.total_objects_detected += objects_count
        self.total_unusual_objects += unusual_count
        
        # Update FPS
        current_fps = self.fps_counter.update()
        
        # Get current memory if not auto-updating
        if not self.auto_update_memory:
            self.memory_monitor.update()
        
        return self.get_current_metrics()
    
    def start_module_timer(self, module_name: str):
        """Start timing a pipeline module."""
        self.latency_tracker.start_timer(module_name)
    
    def end_module_timer(self, module_name: str) -> float:
        """End timing a pipeline module."""
        return self.latency_tracker.end_timer(module_name)
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics snapshot."""
        runtime_seconds = time.time() - self.start_time
        
        return {
            "timestamp": datetime.now().isoformat(),
            "runtime_seconds": runtime_seconds,
            "fps": self.fps_counter.get_fps(),
            "total_frames": self.total_frames,
            "total_people_detected": self.total_people_detected,
            "total_objects_detected": self.total_objects_detected,
            "total_unusual_objects": self.total_unusual_objects,
            "avg_people_per_frame": self.total_people_detected / max(self.total_frames, 1),
            "avg_objects_per_frame": self.total_objects_detected / max(self.total_frames, 1),
            "unusual_detection_rate": self.total_unusual_objects / max(self.total_objects_detected, 1),
            "total_latency_ms": self.latency_tracker.get_total_average_latency(),
            "current_memory_mb": self.memory_monitor.get_current_memory_mb(),
            "peak_memory_mb": self.memory_monitor.get_peak_memory_mb(),
            "avg_memory_mb": self.memory_monitor.get_average_memory_mb(),
        }
    
    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics including per-module timings."""
        basic_metrics = self.get_current_metrics()
        
        # Add module-specific latencies
        basic_metrics["module_latencies"] = self.latency_tracker.get_all_stats()
        
        return basic_metrics
    
    def export_to_csv(self, 
                     filename: str,
                     benchmark_name: str = "performance_test",
                     hardware_info: Optional[Dict[str, str]] = None) -> None:
        """Export metrics to CSV file.
        
        Args:
            filename: Output CSV filename
            benchmark_name: Name of the benchmark
            hardware_info: Optional hardware information
        """
        
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        metrics = self.get_detailed_metrics()
        
        # Prepare row data
        row_data = {
            "timestamp": metrics["timestamp"],
            "benchmark_name": benchmark_name,
            "runtime_seconds": metrics["runtime_seconds"],
            "fps": metrics["fps"],
            "total_frames": metrics["total_frames"],
            "total_people_detected": metrics["total_people_detected"],
            "total_objects_detected": metrics["total_objects_detected"],
            "total_unusual_objects": metrics["total_unusual_objects"],
            "avg_people_per_frame": metrics["avg_people_per_frame"],
            "avg_objects_per_frame": metrics["avg_objects_per_frame"],
            "unusual_detection_rate": metrics["unusual_detection_rate"],
            "total_latency_ms": metrics["total_latency_ms"],
            "current_memory_mb": metrics["current_memory_mb"],
            "peak_memory_mb": metrics["peak_memory_mb"],
            "avg_memory_mb": metrics["avg_memory_mb"],
        }
        
        # Add hardware info if provided
        if hardware_info:
            row_data.update(hardware_info)
        
        # Add module latencies
        for module_name, stats in metrics["module_latencies"].items():
            row_data[f"{module_name}_avg_ms"] = stats["avg_ms"]
            row_data[f"{module_name}_max_ms"] = stats["max_ms"]
        
        # Write to CSV
        file_exists = filepath.exists()
        
        with open(filepath, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=row_data.keys())
            
            if not file_exists:
                writer.writeheader()
            
            writer.writerow(row_data)
    
    def reset(self):
        """Reset all metrics.""" 
        self.fps_counter.reset()
        self.latency_tracker = LatencyTracker(self.latency_tracker.window_size)
        self.memory_monitor.peak_memory_mb = 0.0
        self.memory_monitor.memory_samples.clear()
        
        self.total_frames = 0
        self.total_people_detected = 0
        self.total_objects_detected = 0
        self.total_unusual_objects = 0
        
        self.start_time = time.time()
    
    def __del__(self):
        """Cleanup resources."""
        if self._memory_thread:
            self._stop_memory_thread = True
            self._memory_thread.join(timeout=1.0)


def get_hardware_info() -> Dict[str, str]:
    """Get hardware information for benchmark reports.
    
    Returns:
        Dict: Hardware information
    """
    try:
        # Try to get GPU info using nvidia-ml-py or subprocess
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=5)
        gpu_name = result.stdout.strip().split('\n')[0] if result.returncode == 0 else "No GPU"
    except (ImportError, subprocess.TimeoutExpired, FileNotFoundError, IndexError):
        gpu_name = "Unknown GPU"
    
    return {
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "total_memory_gb": round(psutil.virtual_memory().total / (1024**3), 1),
        "gpu_name": gpu_name,
        "python_version": f"{psutil.sys.version_info.major}.{psutil.sys.version_info.minor}"
    }


# Global metrics tracker instance
_metrics_tracker: Optional['MetricsTracker'] = None


def get_metrics_tracker() -> 'MetricsTracker':
    """Get the global metrics tracker instance.
    
    Returns:
        MetricsTracker: Global metrics tracker
    """
    global _metrics_tracker
    
    if _metrics_tracker is None:
        _metrics_tracker = MetricsTracker()
    
    return _metrics_tracker


def reset_metrics_tracker():
    """Reset the global metrics tracker."""
    global _metrics_tracker
    _metrics_tracker = None
