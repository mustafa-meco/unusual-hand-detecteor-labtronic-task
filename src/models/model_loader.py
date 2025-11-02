"""Model loader for ONNX models with GPU/CPU fallback and optimization.

Provides lazy loading, model warmup, and automatic device selection
for optimal performance on different hardware configurations.
"""

import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
    InferenceSession = ort.InferenceSession
except ImportError:
    ONNX_AVAILABLE = False
    ort = None
    # Type stub for when onnxruntime is not available
    class InferenceSession:
        pass

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

from ..utils.logging import setup_logging

logger = setup_logging().logger


class ModelLoader:
    """ONNX model loader with device optimization and caching."""
    
    def __init__(self, 
                 device: str = "auto",
                 cache_models: bool = True,
                 warmup_iterations: int = 3):
        """Initialize model loader.
        
        Args:
            device: Device preference ("auto", "cuda", "cpu")
            cache_models: Whether to cache loaded models
            warmup_iterations: Number of warmup inferences
        """
        self.device = device
        self.cache_models = cache_models
        self.warmup_iterations = warmup_iterations
        
        # Model cache
        self._model_cache: Dict[str, InferenceSession] = {}
        
        # Available providers
        self.available_providers = self._get_available_providers()
        self.selected_providers = self._select_providers()
        
        logger.info(f"ModelLoader initialized with device={device}")
        logger.info(f"Available providers: {self.available_providers}")
        logger.info(f"Selected providers: {self.selected_providers}")
    
    def _get_available_providers(self) -> List[str]:
        """Get list of available ONNX Runtime providers."""
        if not ONNX_AVAILABLE:
            return []
        
        return ort.get_available_providers()
    
    def _select_providers(self) -> List[str]:
        """Select optimal providers based on device preference."""
        if not ONNX_AVAILABLE:
            return []
        
        available = self.available_providers
        
        if self.device == "cpu":
            # CPU only
            return ["CPUExecutionProvider"]
        
        elif self.device == "cuda":
            # CUDA with optimized configuration
            if "CUDAExecutionProvider" in available:
                return [
                    ("CUDAExecutionProvider", {
                        'device_id': 0,
                        'arena_extend_strategy': 'kNextPowerOfTwo',
                        'gpu_mem_limit': 4 * 1024 * 1024 * 1024,  # 4GB
                        'cudnn_conv_algo_search': 'EXHAUSTIVE',
                        'do_copy_in_default_stream': True,
                    }),
                    "CPUExecutionProvider"
                ]
            else:
                return ["CPUExecutionProvider"]
        
        else:  # auto
            # Auto-select best available with optimized CUDA config
            if "CUDAExecutionProvider" in available:
                return [
                    ("CUDAExecutionProvider", {
                        'device_id': 0, 
                        'arena_extend_strategy': 'kNextPowerOfTwo',
                        'gpu_mem_limit': 4 * 1024 * 1024 * 1024,  # 4GB
                        'cudnn_conv_algo_search': 'EXHAUSTIVE',
                        'do_copy_in_default_stream': True,
                    }),
                    "CPUExecutionProvider"
                ]
            else:
                return ["CPUExecutionProvider"]
    
    def load_model(self, 
                   model_path: str,
                   input_shape: Optional[Union[Tuple[int, ...], List[int]]] = None) -> InferenceSession:
        """Load ONNX model with caching and optimization.
        
        Args:
            model_path: Path to ONNX model file
            input_shape: Expected input shape for warmup (optional)
            
        Returns:
            ort.InferenceSession: Loaded model session
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If model loading fails
        """
        
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime not available. Please install onnxruntime or onnxruntime-gpu")
        
        model_path = str(Path(model_path).resolve())
        
        # Check cache first
        if self.cache_models and model_path in self._model_cache:
            logger.debug(f"Loading cached model: {model_path}")
            return self._model_cache[model_path]
        
        # Check if file exists
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        logger.info(f"Loading ONNX model: {model_path}")
        
        try:
            # Configure session options
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            
            # Create session
            session = ort.InferenceSession(
                model_path,
                sess_options=session_options,
                providers=self.selected_providers
            )
            
            # Log model details
            self._log_model_info(session, model_path)
            
            # Warmup the model
            if input_shape is not None:
                self._warmup_model(session, input_shape)
            
            # Cache the model
            if self.cache_models:
                self._model_cache[model_path] = session
            
            logger.info(f"Model loaded successfully: {Path(model_path).name}")
            return session
            
        except Exception as e:
            logger.error(f"Failed to load model {model_path}: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def _log_model_info(self, session: InferenceSession, model_path: str):
        """Log information about the loaded model."""
        
        # Get model metadata
        try:
            model_meta = session.get_modelmeta()
            logger.info(f"Model metadata:")
            logger.info(f"  - Producer: {model_meta.producer_name}")
            logger.info(f"  - Version: {model_meta.version}")
            logger.info(f"  - Description: {model_meta.description}")
        except:
            pass
        
        # Log input/output info
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        
        logger.info(f"Model inputs ({len(inputs)}):")
        for i, inp in enumerate(inputs):
            logger.info(f"  {i}: {inp.name} {inp.shape} ({inp.type})")
        
        logger.info(f"Model outputs ({len(outputs)}):")
        for i, out in enumerate(outputs):
            logger.info(f"  {i}: {out.name} {out.shape} ({out.type})")
        
        # Log providers being used
        providers = session.get_providers()
        logger.info(f"Active providers: {providers}")
        
        # Log model size
        model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)
        logger.info(f"Model size: {model_size_mb:.1f} MB")
    
    def _warmup_model(self, session: InferenceSession, input_shape: Union[Tuple[int, ...], List[int]]):
        """Warmup model with dummy inferences."""
        
        logger.info(f"Warming up model with {self.warmup_iterations} iterations...")
        
        try:
            # Get input details
            model_input = session.get_inputs()[0]
            input_name = model_input.name
            
            # Handle different input shape formats
            if isinstance(input_shape, (list, tuple)) and len(input_shape) >= 3:
                # Use provided shape
                dummy_shape = tuple(input_shape)
            else:
                # Try to extract from model
                model_shape = model_input.shape
                dummy_shape = tuple(dim if isinstance(dim, int) else 1 for dim in model_shape)
            
            logger.debug(f"Using warmup shape: {dummy_shape}")
            
            # Create dummy input
            dummy_input = np.random.randn(*dummy_shape).astype(np.float32)
            
            # Run warmup iterations
            warmup_times = []
            for i in range(self.warmup_iterations):
                start_time = time.time()
                _ = session.run(None, {input_name: dummy_input})
                elapsed = (time.time() - start_time) * 1000  # Convert to ms
                warmup_times.append(elapsed)
            
            avg_time = np.mean(warmup_times)
            logger.info(f"Warmup complete - Average inference time: {avg_time:.2f}ms")
            
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
    
    def get_model_info(self, model_path: str) -> Dict[str, Any]:
        """Get information about a model without loading it fully.
        
        Args:
            model_path: Path to ONNX model
            
        Returns:
            Dict: Model information
        """
        
        if not ONNX_AVAILABLE:
            return {"error": "ONNX Runtime not available"}
        
        try:
            # Create minimal session just for metadata
            session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            
            info = {
                "path": model_path,
                "exists": Path(model_path).exists(),
                "size_mb": Path(model_path).stat().st_size / (1024 * 1024) if Path(model_path).exists() else 0,
                "inputs": [
                    {
                        "name": inp.name,
                        "shape": inp.shape,
                        "type": inp.type
                    } for inp in inputs
                ],
                "outputs": [
                    {
                        "name": out.name,
                        "shape": out.shape,
                        "type": out.type
                    } for out in outputs
                ]
            }
            
            # Try to get metadata
            try:
                meta = session.get_modelmeta()
                info.update({
                    "producer": meta.producer_name,
                    "version": meta.version,
                    "description": meta.description
                })
            except:
                pass
            
            return info
            
        except Exception as e:
            return {
                "path": model_path,
                "error": str(e),
                "exists": Path(model_path).exists()
            }
    
    def clear_cache(self):
        """Clear the model cache."""
        self._model_cache.clear()
        logger.info("Model cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about cached models."""
        return {
            "cached_models": list(self._model_cache.keys()),
            "cache_size": len(self._model_cache),
            "cache_enabled": self.cache_models
        }


class ModelManager:
    """High-level model management for the detection pipeline."""
    
    def __init__(self, device: str = "auto"):
        """Initialize model manager.
        
        Args:
            device: Device preference
        """
        self.device = device
        self.loader = ModelLoader(device=device)
        
        # Model registry
        self.models: Dict[str, InferenceSession] = {}
        
        logger.info(f"ModelManager initialized with device={device}")
    
    def load_person_detector(self, model_path: str = "models/yolov8n-person.onnx") -> InferenceSession:
        """Load person detection model."""
        if "person_detector" not in self.models:
            self.models["person_detector"] = self.loader.load_model(
                model_path, 
                input_shape=(1, 3, 640, 640)
            )
        return self.models["person_detector"]
    
    def load_objectness_classifier(self, model_path: str = "models/mobilenetv3-objectness.onnx") -> Optional[InferenceSession]:
        """Load objectness classification model."""
        if "objectness_classifier" not in self.models:
            try:
                self.models["objectness_classifier"] = self.loader.load_model(
                    model_path,
                    input_shape=(1, 3, 128, 128)
                )
            except FileNotFoundError:
                logger.warning(f"Objectness model not found: {model_path}")
                logger.info("Using stub classifier - train model with scripts/train_objectness.py")
                return None
        
        return self.models.get("objectness_classifier")
    
    def load_object_classifier(self, model_path: str = "models/mobilenetv3-classifier.onnx") -> Optional[InferenceSession]:
        """Load object classification model."""
        if "object_classifier" not in self.models:
            try:
                self.models["object_classifier"] = self.loader.load_model(
                    model_path,
                    input_shape=(1, 3, 128, 128)
                )
            except FileNotFoundError:
                logger.warning(f"Object classifier not found: {model_path}")
                logger.info("Using stub classifier - train model with scripts/train_classifier.py")
                return None
        
        return self.models.get("object_classifier")
    
    def get_loaded_models(self) -> List[str]:
        """Get list of currently loaded models."""
        return list(self.models.keys())
    
    def unload_model(self, model_name: str) -> bool:
        """Unload a specific model."""
        if model_name in self.models:
            del self.models[model_name]
            logger.info(f"Unloaded model: {model_name}")
            return True
        return False
    
    def unload_all(self):
        """Unload all models and clear cache."""
        self.models.clear()
        self.loader.clear_cache()
        logger.info("All models unloaded")


# Global model manager instance
_model_manager: Optional[ModelManager] = None


def get_model_manager(device: str = "auto") -> ModelManager:
    """Get global model manager instance.
    
    Args:
        device: Device preference
        
    Returns:
        ModelManager: Global model manager
    """
    global _model_manager
    
    if _model_manager is None:
        _model_manager = ModelManager(device=device)
    
    return _model_manager


def reset_model_manager():
    """Reset the global model manager."""
    global _model_manager
    _model_manager = None
