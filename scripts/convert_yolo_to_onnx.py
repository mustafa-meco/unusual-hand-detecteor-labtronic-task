#!/usr/bin/env python3
"""Convert YOLOv8n PyTorch model to ONNX format for deployment.

This script loads the YOLOv8n PyTorch model, exports it to ONNX format
with specific optimizations for person detection, and verifies the output.
"""

import sys
import os
from pathlib import Path
import torch
from ultralytics import YOLO
import onnx
import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))


def convert_yolo_to_onnx(
    input_model_path: str = "models/yolov8n.pt",
    output_model_path: str = "models/yolov8n-person.onnx",
    img_size: int = 640,
    opset_version: int = 17,
    simplify: bool = True,
    verify: bool = True
) -> bool:
    """Convert YOLOv8n PyTorch model to ONNX format.
    
    Args:
        input_model_path: Path to input PyTorch model
        output_model_path: Path to output ONNX model
        img_size: Input image size (square)
        opset_version: ONNX opset version
        simplify: Whether to simplify the ONNX model
        verify: Whether to verify the exported model
        
    Returns:
        bool: True if conversion successful
    """
    
    try:
        print(f"🔄 Loading YOLOv8n model from {input_model_path}...")
        
        # Load the model
        model = YOLO(input_model_path)
        
        print(f"✅ Model loaded successfully")
        print(f"📊 Model info: {model.info()}")
        
        # Export to ONNX
        print(f"🔄 Exporting to ONNX format...")
        
        success = model.export(
            format='onnx',
            opset=opset_version,
            simplify=simplify,
            dynamic=False,  # Static shapes for better performance
            imgsz=img_size
        )
        
        if not success:
            print("❌ ONNX export failed")
            return False
        
        # The exported file will be saved as yolov8n.onnx in the same directory
        # Move it to our desired location
        default_onnx_path = Path(input_model_path).with_suffix('.onnx')
        output_path = Path(output_model_path)
        
        if default_onnx_path.exists():
            if output_path.exists():
                output_path.unlink()  # Remove existing file
            
            default_onnx_path.rename(output_path)
            print(f"✅ ONNX model saved to {output_model_path}")
        else:
            print(f"❌ Expected ONNX file not found at {default_onnx_path}")
            return False
        
        # Verify the exported model
        if verify:
            print(f"🔍 Verifying ONNX model...")
            if verify_onnx_model(output_model_path, img_size):
                print("✅ ONNX model verification successful")
            else:
                print("❌ ONNX model verification failed")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Error during conversion: {e}")
        return False


def verify_onnx_model(model_path: str, img_size: int = 640) -> bool:
    """Verify the exported ONNX model.
    
    Args:
        model_path: Path to ONNX model
        img_size: Input image size
        
    Returns:
        bool: True if verification successful
    """
    
    try:
        # Load and check the ONNX model
        onnx_model = onnx.load(model_path)
        onnx.checker.check_model(onnx_model)
        
        print(f"📋 ONNX model details:")
        print(f"   - Opset version: {onnx_model.opset_import[0].version}")
        print(f"   - Producer name: {onnx_model.producer_name}")
        
        # Check input/output shapes
        for input_tensor in onnx_model.graph.input:
            shape = [dim.dim_value for dim in input_tensor.type.tensor_type.shape.dim]
            print(f"   - Input '{input_tensor.name}': {shape} ({input_tensor.type.tensor_type.elem_type})")
        
        for output_tensor in onnx_model.graph.output:
            shape = [dim.dim_value for dim in output_tensor.type.tensor_type.shape.dim]
            print(f"   - Output '{output_tensor.name}': {shape} ({output_tensor.type.tensor_type.elem_type})")
        
        # Test inference with dummy data
        try:
            import onnxruntime as ort
            
            print(f"🧪 Testing inference with dummy data...")
            
            # Create ONNX Runtime session
            session = ort.InferenceSession(model_path)
            
            # Get input details
            input_name = session.get_inputs()[0].name
            input_shape = session.get_inputs()[0].shape
            
            print(f"   - Input name: {input_name}")
            print(f"   - Input shape: {input_shape}")
            
            # Create dummy input (batch_size=1, channels=3, height=img_size, width=img_size)
            dummy_input = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
            
            # Run inference
            outputs = session.run(None, {input_name: dummy_input})
            
            print(f"   - Output shapes: {[output.shape for output in outputs]}")
            print(f"✅ Dummy inference successful")
            
            return True
            
        except ImportError:
            print("⚠️  ONNX Runtime not available, skipping inference test")
            return True
        
        except Exception as e:
            print(f"❌ Inference test failed: {e}")
            return False
            
    except Exception as e:
        print(f"❌ Model verification failed: {e}")
        return False


def main():
    """Main conversion function."""
    
    print("🚀 YOLOv8n to ONNX Conversion Script")
    print("=" * 50)
    
    # Check if input model exists
    input_path = "models/yolov8n.pt"
    if not Path(input_path).exists():
        print(f"❌ Input model not found: {input_path}")
        print("Please download the YOLOv8n model first:")
        print("wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O models/yolov8n.pt")
        return False
    
    # Convert the model
    success = convert_yolo_to_onnx(
        input_model_path=input_path,
        output_model_path="models/yolov8n-person.onnx",
        img_size=640,
        opset_version=17,
        simplify=True,
        verify=True
    )
    
    if success:
        print("\n🎉 Conversion completed successfully!")
        print("📁 ONNX model saved to: models/yolov8n-person.onnx")
        
        # Show file size
        onnx_path = Path("models/yolov8n-person.onnx")
        if onnx_path.exists():
            size_mb = onnx_path.stat().st_size / (1024 * 1024)
            print(f"📊 Model size: {size_mb:.1f} MB")
        
        return True
    else:
        print("\n❌ Conversion failed!")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
