import torch

print("=" * 50)
print("GPU VERIFICATION")
print("=" * 50)
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version: {torch.version.cuda}")
print(f"Number of GPUs: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}:")
        print(f"  Name: {torch.cuda.get_device_name(i)}")
        print(f"  Capability: {torch.cuda.get_device_capability(i)}")
        print(f"  Total Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    
    # Test tensor on GPU
    x = torch.randn(100, 100).cuda()
    print(f"\nTest tensor device: {x.device}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")
else:
    print("\nWARNING: CUDA is NOT available. Training will run on CPU (very slow).")
print("=" * 50)
