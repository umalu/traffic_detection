#!/usr/bin/env python3
"""
STEP 1 — Environment Setup & Validation
Traffic Analysis Pipeline — Hanoi Intersections
Kiểm tra môi trường và cài đặt thư viện cần thiết
"""

import subprocess
import sys
import importlib
import os

REQUIRED = [
    ("opencv-python",     "cv2",          "4.8.1.78"),
    ("ultralytics",       "ultralytics",  "8.2.18"),
    ("numpy",             "numpy",        "1.26.4"),
    ("pandas",            "pandas",       "2.2.2"),
    ("scipy",             "scipy",        "1.13.0"),
    ("filterpy",          "filterpy",     "1.4.5"),
    ("lap",               "lap",          "0.4.0"),
]

OPTIONAL = [
    ("torch",             "torch"),   # YOLOv8 backend
]

def check_or_install(pkg_name, import_name, version=None):
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  ✅ {pkg_name} ({ver}) already installed")
        return True
    except ImportError:
        install_str = f"{pkg_name}=={version}" if version else pkg_name
        print(f"  ⬇️  Installing {install_str} ...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", install_str, "--quiet"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"  ✅ {pkg_name} installed successfully")
            return True
        else:
            print(f"  ❌ Failed to install {pkg_name}: {result.stderr[:200]}")
            return False

def check_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✅ GPU available: {torch.cuda.get_device_name(0)}")
            return "cuda"
        else:
            print("  ℹ️  No GPU detected — using CPU (slower but fully functional)")
            return "cpu"
    except ImportError:
        print("  ℹ️  PyTorch not available — CPU mode via ONNX")
        return "cpu"

def check_videos(video_dir="C:/Users/Jang/Documents"):
    videos = ["hangkhay.mp4", "loduc.mp4", "nguyendu.mp4", "thaiha.mp4"]
    ok = True
    for v in videos:
        path = os.path.join(video_dir, v)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / 1e6
            print(f"  ✅ {v} found ({size_mb:.1f} MB)")
        else:
            print(f"  ❌ {v} NOT FOUND at {path}")
            ok = False
    return ok

def main():
    print("=" * 60)
    print("STEP 1 — Environment Setup")
    print("Traffic Analysis Pipeline v1.0")
    print("=" * 60)

    print("\n[1/4] Checking required packages...")
    all_ok = True
    for pkg, imp, ver in REQUIRED:
        ok = check_or_install(pkg, imp, ver)
        all_ok = all_ok and ok

    print("\n[2/4] Checking optional packages (PyTorch/CUDA)...")
    for pkg, imp in OPTIONAL:
        check_or_install(pkg, imp)

    print("\n[3/4] Checking GPU/CPU availability...")
    device = check_gpu()

    print("\n[4/4] Verifying video files...")
    videos_ok = check_videos()

    print("\n" + "=" * 60)
    if all_ok and videos_ok:
        print("✅ STEP 1 PASSED — Environment ready")
        print(f"   Compute device: {device.upper()}")
    else:
        print("⚠️  STEP 1 WARNING — Some checks failed (see above)")

    # Save device config for downstream steps
    os.makedirs("output", exist_ok=True)
    with open("output/device.txt", "w") as f:
        f.write(device)
    print(f"\n   Device config saved → output/device.txt")
    return device

if __name__ == "__main__":
    main()
