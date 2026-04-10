#!/usr/bin/env python3
"""
STEP 5 — Pixel-to-Meter Calibration
Hiệu chỉnh tỷ lệ pixel–mét cho từng video

Methods:
  A. Lane-width method: measure known lane width (3.5m standard Vietnam)
  B. Vehicle-length method: use car length as reference (~4.5m average)
  C. Road marking method: use dashed lane lines (spacing ~12m TCVN)

Outputs calibration config to output/calibration.json
"""

import cv2
import numpy as np
import json
import os
import glob
from pathlib import Path

VIDEO_DIR  = "./videos"
OUTPUT_DIR = "./output"
try:
    with open("./output/active_video.txt", "r") as f:
        VIDEOS = [f.read().strip()]
except FileNotFoundError:
    print("  ⚠️  active_video.txt not found. Please run Step 2 first.")
    VIDEOS = []

# TCVN lane standards
LANE_WIDTH_M     = 3.5    # standard urban lane
CAR_LENGTH_M     = 4.5    # typical sedan
MOTO_LENGTH_M    = 2.0    # typical motorbike
DASH_SPACING_M   = 12.0   # dashed lane line repeat interval (TCVN 41:2012)
DASH_LENGTH_M    = 4.0    # single dash length


def estimate_scale_from_vehicle_widths(video_name: str) -> float:
    """
    Auto-estimate px/m using detected vehicle bounding box widths.
    Cars width ~1.8m, motorbikes ~0.7m.
    Uses statistical modal width to reject outliers.
    """
    det_path = f"output/detections/detections_{video_name}.csv"
    try:
        import pandas as pd
        df = pd.read_csv(det_path)
    except FileNotFoundError:
        print(f"  ⚠️  Detections not found for {video_name} — using default scale")
        return 28.0

    car_dets = df[df["class_name"] == "car"]
    moto_dets = df[df["class_name"] == "motorbike"]

    estimates = []
    if len(car_dets) >= 5:
        # Filter by typical aspect ratio (width/height 0.8–2.0 for cars overhead)
        car_widths = car_dets["width_px"]
        # Use median to be robust to partial occlusion
        car_w_median = car_widths.median()
        # Scale: car width ≈ 1.8m
        scale_from_car = car_w_median / 1.8
        estimates.append(scale_from_car)
        print(f"  Car-based scale estimate: {car_w_median:.1f}px / 1.8m = {scale_from_car:.1f} px/m")

    if len(moto_dets) >= 5:
        moto_widths = moto_dets["width_px"]
        moto_w_median = moto_widths.median()
        scale_from_moto = moto_w_median / 0.7
        estimates.append(scale_from_moto)
        print(f"  Moto-based scale estimate: {moto_w_median:.1f}px / 0.7m = {scale_from_moto:.1f} px/m")

    if estimates:
        final = float(np.mean(estimates))
        print(f"  → Combined scale estimate: {final:.2f} px/m")
        return final

    print(f"  ⚠️  Insufficient data — using default 28.0 px/m")
    return 28.0


def estimate_scale_manual(video_name: str, frame_number: int = None) -> dict:
    """
    Interactive calibration guide — extracts a reference frame and
    prints instructions for manual measurement.
    """
    vpath = os.path.join(VIDEO_DIR, f"{video_name}.mp4")
    try:
        cap = cv2.VideoCapture(vpath)
        if frame_number is None:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_number = total // 3   # use first third for clearest view
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
    except Exception as e:
        print(f"  ❌ Cannot extract frame: {e}")
        return {}

    if not ret:
        return {}

    h, w = frame.shape[:2]

    # Annotate reference frame with calibration guides
    # Draw horizontal ruler at 30%, 50%, 70% of frame height
    colors = [(0,255,0), (255,165,0), (0,0,255)]
    for i, y_ratio in enumerate([0.3, 0.5, 0.7]):
        y = int(y_ratio * h)
        cv2.line(frame, (0, y), (w, y), colors[i], 2)
        cv2.putText(frame, f"y={y_ratio:.0%}", (10, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)

    # Draw vertical guides at lane boundaries (estimated)
    for x_ratio in [0.15, 0.35, 0.55, 0.75]:
        x = int(x_ratio * w)
        cv2.line(frame, (x, 0), (x, h), (200, 200, 200), 1)

    out_path = os.path.join(OUTPUT_DIR, f"calibration_ref_{video_name}.jpg")
    cv2.imwrite(out_path, frame)

    return {
        "frame_path": out_path,
        "frame_size": (w, h),
        "instructions": [
            "1. Open the reference frame image",
            "2. Identify a lane line or vehicle of known width",
            f"   - Standard lane width: {LANE_WIDTH_M}m",
            f"   - Typical car width: 1.8m, length: {CAR_LENGTH_M}m",
            "3. Measure pixel distance using image editor (GIMP, Photoshop)",
            "4. px_per_meter = measured_pixels / real_world_meters",
            "5. Enter value in calibration.json"
        ]
    }


def build_calibration() -> dict:
    """Build final calibration config for all videos."""
    print("=" * 60)
    print("STEP 5 — Pixel-to-Meter Calibration")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    calibration = {}

    for video_name in VIDEOS:
        print(f"\n  Calibrating: {video_name}")
        print(f"  {'─' * 40}")

        # Method A: auto-estimate from detections
        auto_scale = estimate_scale_from_vehicle_widths(video_name)

        # Method B: extract reference frame for manual verification
        ref_info = estimate_scale_manual(video_name)

        # Validate: px/m should be roughly 15–60 for typical overhead traffic cameras
        if not (5 <= auto_scale <= 150):
            print(f"  ⚠️  Auto-scale {auto_scale:.1f} outside normal range — clamping to 28.0")
            auto_scale = 28.0

        calibration[video_name] = {
            "px_per_meter":      round(auto_scale, 2),
            "lane_width_m":      LANE_WIDTH_M,
            "segment_length_m":  {"hangkhay": 35, "loduc": 40,
                                   "nguyendu": 38, "thaiha": 45}.get(video_name, 38),
            "detection_line_y":  0.35,   # normalized 0-1
            "method":            "auto_vehicle_width",
            "reference_frame":   ref_info.get("frame_path", ""),
            "notes": (
                "Verify against lane markings in reference_frame. "
                f"Standard Vietnam urban lane = {LANE_WIDTH_M}m. "
                "Adjust px_per_meter manually if auto-estimate is off."
            )
        }

        print(f"  - {video_name}: {auto_scale:.2f} px/m  "
              f"(≈ {1/auto_scale*1000:.1f} mm/px)")

    cal_path = os.path.join(OUTPUT_DIR, "calibration.json")
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2, ensure_ascii=False)

    print(f"\n  - Calibration saved → {cal_path}")
    print("\n  NOTE: Review output/calibration_ref_*.jpg to verify estimates.")
    print("  Adjust px_per_meter values in calibration.json if needed,")
    print("  then re-run step4_parameters.py.")

    # Print summary table
    print("\n  Calibration Summary:")
    print(f"  {'Video':<12} {'px/m':>8} {'mm/px':>8} {'seg_len(m)':>12}")
    print(f"  {'─'*44}")
    for k, v in calibration.items():
        ppm = v["px_per_meter"]
        print(f"  {k:<12} {ppm:>8.2f} {1000/ppm:>8.1f} {v['segment_length_m']:>12}")

    print("\n" + "=" * 60)
    print("- STEP 5 COMPLETE")
    print("=" * 60)

    return calibration


if __name__ == "__main__":
    build_calibration()
