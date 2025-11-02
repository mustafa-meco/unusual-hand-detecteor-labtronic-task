#!/bin/bash
# Virtual Environment Setup Script for Unusual Object Detector
# Usage: ./scripts/setup_env.sh

set -e  # Exit on error

echo "🚀 Setting up Unusual Object Detector environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
required_version="3.10"

if [[ $(echo "$python_version >= $required_version" | bc -l 2>/dev/null || echo 0) -eq 0 ]]; then
    echo "❌ Error: Python $required_version+ required, found $python_version"
    echo "Please install Python $required_version or newer"
    exit 1
fi

echo "✅ Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
else
    echo "📦 Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📥 Installing requirements..."
pip install -r requirements.txt

# Verify CUDA availability
echo "🔍 Checking CUDA availability..."
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total,cuda_version --format=csv,noheader,nounits
    
    # Test PyTorch CUDA
    python3 -c "import torch; print(f'✅ PyTorch CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU count: {torch.cuda.device_count()}')"
else
    echo "⚠️  Warning: nvidia-smi not found. CUDA may not be available."
    python3 -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}')"
fi

echo ""
echo "🎉 Setup complete!"
echo ""
echo "To activate the environment in the future, run:"
echo "    source venv/bin/activate"
echo ""
echo "To run the detection system:"
echo "    python -m src.cli.detect --help"
