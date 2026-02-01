"""
Export Models to ONNX Format.

Usage:
    python -m scripts.export_onnx --checkpoint checkpoints/best.pt --output models/

Exports trained PyTorch models to ONNX format for optimized inference.
"""
import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml.training.trainer import create_model, TrainingConfig
from src.ml.inference.engine import export_to_onnx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Export model to ONNX')
    
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='models',
        help='Output directory for ONNX model'
    )
    parser.add_argument(
        '--name',
        type=str,
        default=None,
        help='Output filename (default: model_type.onnx)'
    )
    parser.add_argument(
        '--opset',
        type=int,
        default=14,
        help='ONNX opset version'
    )
    parser.add_argument(
        '--quantize',
        action='store_true',
        help='Apply dynamic quantization'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load checkpoint
    logger.info(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    # Recreate model
    config = TrainingConfig(**checkpoint['config'])
    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"Loaded {config.model_type} model")
    
    # Create output path
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_name = args.name or f"{config.model_type}.onnx"
    output_path = output_dir / output_name
    
    # Export
    export_to_onnx(model, str(output_path), config.num_champions)
    
    # Quantize if requested
    if args.quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            
            quantized_path = output_dir / f"{config.model_type}_quantized.onnx"
            quantize_dynamic(
                str(output_path),
                str(quantized_path),
                weight_type=QuantType.QUInt8
            )
            logger.info(f"Quantized model saved to {quantized_path}")
        except ImportError:
            logger.warning("onnxruntime.quantization not available, skipping")
    
    logger.info(f"ONNX model exported to {output_path}")


if __name__ == '__main__':
    main()
