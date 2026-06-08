"""
GPU Configuration for NVIDIA Thor
System: NVIDIA Thor GPU
CUDA Version: 13.0
Driver Version: 580.00
Date: 2026-04-28
"""

import torch
import os

# GPU Configuration
GPU_CONFIG = {
    "gpu_name": "NVIDIA Thor",
    "cuda_version": "13.0",
    "driver_version": "580.00",
    "compute_capability": "9.0",  # Adjust based on your specific Thor variant
    "available_memory_gb": 24,  # Adjust based on your Thor GPU memory
}

# Optimized Training Parameters
TRAINING_CONFIG = {
    # Batch sizes optimized for NVIDIA Thor
    "batch_size_single_gpu": 32,
    "batch_size_multi_gpu": 64,
    
    # Memory optimization
    "mixed_precision": True,  # Use AMP for faster training and lower memory
    "gradient_checkpointing": True,  # Reduce memory usage
    "pin_memory": True,  # Faster data loading
    
    # Learning rate and optimization
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "num_workers": 8,  # Data loading threads
    
    # Training strategy
    "use_distributed_data_parallel": True,  # For multi-GPU training
    "use_apex": True,  # Advanced mixed precision
}

# CUDA Environment Variables
def set_cuda_env():
    """Set CUDA environment variables for optimal performance"""
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # Enable async kernel launches
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Adjust GPU index if needed
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'  # For deterministic operations

def verify_gpu():
    """Verify GPU availability and configuration"""
    print("=" * 60)
    print("GPU CONFIGURATION VERIFICATION")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available!")
        return False
    
    print(f"✓ CUDA Available: {torch.cuda.is_available()}")
    print(f"✓ GPU Count: {torch.cuda.device_count()}")
    print(f"✓ GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"✓ CUDA Version: {torch.version.cuda}")
    print(f"✓ cuDNN Version: {torch.backends.cudnn.version()}")
    
    # Memory info
    props = torch.cuda.get_device_properties(0)
    print(f"✓ GPU Memory: {props.total_memory / 1e9:.2f} GB")
    print(f"✓ Max Threads per Block: {props.max_threads_per_block}")
    
    # Set optimal cudnn settings
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    print(f"✓ cuDNN Benchmark: Enabled")
    
    print("=" * 60)
    return True

def get_device():
    """Get the appropriate device for training"""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
        return device
    else:
        print("CUDA not available, falling back to CPU")
        return torch.device("cpu")

if __name__ == "__main__":
    set_cuda_env()
    verify_gpu()
