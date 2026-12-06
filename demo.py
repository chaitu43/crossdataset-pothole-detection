#!/usr/bin/env python3
"""
Quick Demo Script for Cross-Dataset Pothole Detection
----------------------------------------------------
Run this file in the same folder as your project.

Usage:
    python demo.py
    python demo.py --image path/to/image.jpg
    python demo.py --folder demo_images/
    python demo.py --webcam
    python demo.py --video road.mp4
"""

import argparse
from pathlib import Path
import cv2
import sys

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics not installed. Run: pip install ultralytics")
    sys.exit(1)


# ============================================================
# CONFIG – update paths if your weights are in different places
# ============================================================
BASELINE_WEIGHTS = "runs/cross_dataset/baseline_aegis/weights/best.pt"
MULTI_WEIGHTS    = "runs/cross_dataset/multi_source/weights/best.pt"

# Fallback locations (common alternatives)
FALLBACK_BASELINE = [
    "runs/detect/baseline_aegis/weights/best.pt",
    "runs/cross_dataset/baseline/weights/best.pt",
    "baseline_aegis/weights/best.pt",
]
FALLBACK_MULTI = [
    "runs/detect/multi_source/weights/best.pt",
    "runs/cross_dataset/multi_source_fast/weights/best.pt",
    "multi_source/weights/best.pt",
]


def find_weights(primary: str, fallbacks: list) -> str:
    """Return the first existing weights path."""
    if Path(primary).exists():
        return primary
    for path in fallbacks:
        if Path(path).exists():
            return path
    return None


def load_models():
    baseline_path = find_weights(BASELINE_WEIGHTS, FALLBACK_BASELINE)
    multi_path = find_weights(MULTI_WEIGHTS, FALLBACK_MULTI)

    models = {}

    if baseline_path:
        print(f"[+] Loading Baseline  → {baseline_path}")
        models["baseline"] = YOLO(baseline_path)
    else:
        print("[!] Baseline weights not found")

    if multi_path:
        print(f"[+] Loading Multi-source → {multi_path}")
        models["multi"] = YOLO(multi_path)
    else:
        print("[!] Multi-source weights not found")

    if not models:
        print("\nError: No trained weights found.")
        print("Please update BASELINE_WEIGHTS / MULTI_WEIGHTS paths at the top of this file.")
        sys.exit(1)

    return models


def predict_image(models: dict, image_path: str, conf: float = 0.25, save: bool = True):
    """Run all available models on a single image and show/save results."""
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return

    print(f"\nProcessing: {image_path.name}")

    for name, model in models.items():
        results = model.predict(
            source=str(image_path),
            conf=conf,
            save=save,
            project="demo_results",
            name=name,
            exist_ok=True,
            verbose=False,
        )
        num_dets = len(results[0].boxes) if results[0].boxes is not None else 0
        print(f"  {name:12s} → {num_dets} pothole(s) detected")

    if save:
        print(f"\nResults saved in: demo_results/")


def predict_folder(models: dict, folder: str, conf: float = 0.25, max_images: int = 10):
    """Run on all images in a folder."""
    folder = Path(folder)
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return

    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    images = []
    for ext in extensions:
        images.extend(folder.glob(ext))
        images.extend(folder.glob(ext.upper()))

    images = sorted(images)[:max_images]

    if not images:
        print(f"No images found in {folder}")
        return

    print(f"Found {len(images)} image(s). Running demo...\n")
    for img in images:
        predict_image(models, img, conf=conf, save=True)


def predict_webcam(models: dict, conf: float = 0.3):
    """Live webcam demo (uses multi-source model if available, else baseline)."""
    model = models.get("multi") or models.get("baseline")
    print("Starting webcam... Press 'q' to quit.")
    model.predict(source=0, conf=conf, show=True, verbose=False)


def predict_video(models: dict, video_path: str, conf: float = 0.3):
    """Run on a video file."""
    model = models.get("multi") or models.get("baseline")
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return

    print(f"Processing video: {video_path.name}")
    model.predict(
        source=str(video_path),
        conf=conf,
        save=True,
        project="demo_results",
        name="video",
        exist_ok=True,
    )
    print("Video results saved in: demo_results/video/")


def main():
    parser = argparse.ArgumentParser(description="Quick Pothole Detection Demo")
    parser.add_argument("--image", type=str, help="Path to a single image")
    parser.add_argument("--folder", type=str, default="demo_images", help="Folder of images (default: demo_images/)")
    parser.add_argument("--webcam", action="store_true", help="Run on webcam")
    parser.add_argument("--video", type=str, help="Path to a video file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    args = parser.parse_args()

    print("=" * 55)
    print("  Cross-Dataset Pothole Detection – Quick Demo")
    print("=" * 55)

    models = load_models()

    if args.webcam:
        predict_webcam(models, conf=args.conf)
    elif args.video:
        predict_video(models, args.video, conf=args.conf)
    elif args.image:
        predict_image(models, args.image, conf=args.conf)
    else:
        # Default: try demo_images folder
        folder = Path(args.folder)
        if folder.exists() and any(folder.glob("*")):
            predict_folder(models, args.folder, conf=args.conf)
        else:
            print(f"\nNo images found in '{args.folder}/'")
            print("Usage examples:")
            print("  python demo.py --image test.jpg")
            print("  python demo.py --folder my_images/")
            print("  python demo.py --webcam")
            print("  python demo.py --video road.mp4")
            print("\nTip: Put some test images inside a folder called 'demo_images/' and run again.")


if __name__ == "__main__":
    main()
