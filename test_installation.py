"""
Test script to verify the installation is working correctly
"""

import sys

def test_imports():
    """Test that all required packages can be imported"""
    print("Testing package imports...")
    
    required_packages = [
        ("torch", "PyTorch"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("transformers", "Transformers"),
        ("diffusers", "Diffusers"),
        ("tqdm", "tqdm"),
    ]
    
    failed = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError as e:
            print(f"  ✗ {name} - {str(e)}")
            failed.append(name)
    
    return len(failed) == 0

def test_cuda():
    """Test CUDA availability"""
    print("\nTesting CUDA...")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available")
            print(f"    Device: {torch.cuda.get_device_name(0)}")
            print(f"    Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print(f"  ⚠ CUDA not available - video processing will be very slow on CPU")
            return True  # Not a hard failure
    except Exception as e:
        print(f"  ✗ Error checking CUDA: {str(e)}")
        return False

def test_qwenimage_modules():
    """Test that custom qwenimage modules can be imported"""
    print("\nTesting custom modules...")
    
    # Required modules
    required_modules = [
        "qwenimage.pipeline_qwenimage_edit_plus",
        "qwenimage.transformer_qwenimage",
        "qwenimage.qwen_fa3_processor",
    ]
    
    # Optional modules (only needed for HuggingFace Spaces)
    optional_modules = [
        "optimization",
    ]
    
    failed = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            print(f"  ✗ {module} - {str(e)}")
            failed.append(module)
    
    for module in optional_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError:
            print(f"  ⚠ {module} (optional - not needed for local processing)")
    
    return len(failed) == 0

def test_video_scripts():
    """Test that video processing scripts exist and are readable"""
    print("\nTesting video processing scripts...")
    
    import os
    
    scripts = [
        "process_video.py",
        "batch_process_videos.py",
        "app.py",
    ]
    
    all_exist = True
    
    for script in scripts:
        if os.path.exists(script):
            print(f"  ✓ {script}")
        else:
            print(f"  ✗ {script} not found")
            all_exist = False
    
    return all_exist

def main():
    print("="*60)
    print("Qwen-Image-2509 Video Processing - Installation Test")
    print("="*60)
    print()
    
    tests = [
        ("Package imports", test_imports),
        ("CUDA support", test_cuda),
        ("Custom modules", test_qwenimage_modules),
        ("Video scripts", test_video_scripts),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n  ✗ Test failed with exception: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {test_name}")
        if not passed:
            all_passed = False
    
    print()
    
    if all_passed:
        print("✓ All tests passed! You're ready to process videos.")
        print("\nNext steps:")
        print("  1. Run 'python process_video.py --help' to see all options")
        print("  2. Try processing a test video with --max-frames 10")
        print("  3. See VIDEO_PROCESSING.md for detailed documentation")
        return 0
    else:
        print("✗ Some tests failed. Please install missing dependencies:")
        print("  pip install -r requirements.txt")
        print("\nIf issues persist, check that you have:")
        print("  - Python 3.8 or higher")
        print("  - CUDA-capable GPU with drivers installed")
        print("  - Sufficient disk space for model downloads")
        return 1

if __name__ == "__main__":
    sys.exit(main())

