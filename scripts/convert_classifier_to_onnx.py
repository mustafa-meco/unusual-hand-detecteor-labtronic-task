"""Convert 4-class object classifier from PyTorch to ONNX format.

For efficient inference with ONNX Runtime.
"""

import argparse
from pathlib import Path

import torch
import onnx
import onnxruntime as ort
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.train_classifier import ObjectClassifier
from src.utils.logging import setup_logging

logger = setup_logging().logger


def convert_to_onnx(
    pytorch_model_path: str,
    onnx_output_path: str,
    num_classes: int = 4,
    input_size: tuple = (128, 128),
    opset_version: int = 17,
    verify: bool = True
):
    """Convert PyTorch classifier to ONNX.
    
    Args:
        pytorch_model_path: Path to PyTorch .pth file
        onnx_output_path: Output path for ONNX model
        num_classes: Number of output classes
        input_size: Input image size (H, W)
        opset_version: ONNX opset version
        verify: Verify conversion by comparing outputs
    """
    logger.info(f"Converting {pytorch_model_path} to ONNX format...")
    
    # Load PyTorch model
    model = ObjectClassifier(num_classes=num_classes, pretrained=False)
    state_dict = torch.load(pytorch_model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    
    logger.info(f"Loaded PyTorch model: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, input_size[0], input_size[1])
    
    # Export to ONNX
    output_path = Path(onnx_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    logger.info(f"Exported ONNX model to: {output_path}")
    
    # Check ONNX model
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    logger.info("✓ ONNX model check passed")
    
    # Get model info
    file_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"  File size: {file_size:.2f} MB")
    
    # Verify conversion
    if verify:
        logger.info("\nVerifying conversion...")
        
        # PyTorch inference
        with torch.no_grad():
            pytorch_output = model(dummy_input).numpy()
        
        # ONNX Runtime inference
        ort_session = ort.InferenceSession(str(output_path))
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        onnx_output = ort_session.run(None, ort_inputs)[0]
        
        # Compare outputs
        max_diff = np.abs(pytorch_output - onnx_output).max()
        mean_diff = np.abs(pytorch_output - onnx_output).mean()
        
        logger.info(f"  Max difference: {max_diff:.6f}")
        logger.info(f"  Mean difference: {mean_diff:.6f}")
        
        if max_diff < 1e-4:
            logger.info("  ✓ Conversion verified - outputs match!")
        else:
            logger.warning(f"  ⚠ Large difference detected: {max_diff}")
        
        # Test predictions
        logger.info("\nTesting predictions...")
        class_names = ['cell phone', 'handbag', 'cup', 'umbrella']
        
        # PyTorch prediction
        pytorch_probs = torch.softmax(torch.from_numpy(pytorch_output), dim=1).numpy()
        pytorch_pred = pytorch_probs.argmax(axis=1)[0]
        
        # ONNX prediction
        onnx_probs = np.exp(onnx_output) / np.exp(onnx_output).sum(axis=1, keepdims=True)
        onnx_pred = onnx_probs.argmax(axis=1)[0]
        
        logger.info(f"  PyTorch: {class_names[pytorch_pred]} ({pytorch_probs[0, pytorch_pred]:.2%})")
        logger.info(f"  ONNX: {class_names[onnx_pred]} ({onnx_probs[0, onnx_pred]:.2%})")
        
        # Test with different batch sizes
        logger.info("\nTesting dynamic batch sizes...")
        for batch_size in [1, 4, 8]:
            test_input = torch.randn(batch_size, 3, input_size[0], input_size[1])
            ort_inputs = {ort_session.get_inputs()[0].name: test_input.numpy()}
            output = ort_session.run(None, ort_inputs)[0]
            logger.info(f"  Batch size {batch_size}: output shape {output.shape}")
        
        logger.info("  ✓ Dynamic batching works!")
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Conversion complete!")
    logger.info(f"  ONNX model: {output_path}")
    logger.info(f"  File size: {file_size:.2f} MB")
    logger.info(f"  Opset version: {opset_version}")
    logger.info(f"  Classes: cell phone, handbag, cup, umbrella")
    logger.info(f"{'='*50}\n")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert 4-class classifier to ONNX")
    parser.add_argument('--input', required=True, help='Input PyTorch .pth file')
    parser.add_argument('--output', required=True, help='Output ONNX file path')
    parser.add_argument('--num-classes', type=int, default=4, help='Number of classes')
    parser.add_argument('--input-size', type=int, nargs=2, default=[128, 128],
                       help='Input size (height width)')
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version')
    parser.add_argument('--no-verify', action='store_true', help='Skip verification')
    
    args = parser.parse_args()
    
    convert_to_onnx(
        args.input,
        args.output,
        args.num_classes,
        tuple(args.input_size),
        args.opset,
        not args.no_verify
    )


if __name__ == '__main__':
    main()
