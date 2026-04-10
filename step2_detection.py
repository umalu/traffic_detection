#!/usr/bin/env python3
"""
STEP 2 — Vehicle Detection using YOLOv8
Phát hiện phương tiện giao thông bằng YOLOv8
Supports: motorbike, car, bus, truck
Output: detections_{video}.csv per video
"""

import cv2
import numpy as np
import pandas as pd
import os
import sys
import time
import json
import glob
from datetime import datetime
from pathlib import Path

# ─── CHANGE 2: Single video input ─────────────────────────────────────────────
# Set this to the path of the video file you want to process.
#  Hàng Khay | Lò Đúc | Nguyễn Du | Thái Hà  
INPUT_VIDEO_PATH = "./videos/nguyendu.mp4"

# ─── CHANGE 1: Sidewalk exclusion zone ────────────────────────────────────────
# Polygon (list of [x, y] pixel coordinates) defining the sidewalk area.
# Any vehicle whose bounding-box centre falls inside this polygon is ignored
# and will never be tracked or counted as a violation.
# To adjust: replace the coordinates below with those matching your camera's
# sidewalk region. You can read pixel positions from any image editor or from
# a single extracted frame. Add/remove points as needed for an accurate polygon.
SIDEWALK_ZONE = np.array([
    [0,    900],
    [200,  900],
    [200, 1080],
    [0,   1080],
], dtype=np.int32)
# ──────────────────────────────────────────────────────────────────────────────

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
VIDEO_DIR   = "./videos"
OUTPUT_DIR  = "./output/detections"
MODEL_NAME  = "yolov8m.pt"          # nano = fastest; swap to yolov8s for better accuracy

# COCO class IDs that map to our vehicle types
VEHICLE_CLASSES = {
    1:  "bicycle",
    2:  "car",
    3:  "motorbike",
    5:  "bus",
    7:  "truck",
}

# Confidence threshold — lower catches more motorbikes in occlusion
CONF_THRESHOLD  = 0.15
IOU_THRESHOLD   = 0.45
IMGSZ           = 1280

VIDEOS = {
    "hangkhay":  "hangkhay.mp4",
    "loduc":     "loduc.mp4",
    "nguyendu":  "nguyendu.mp4",
    "thaiha":    "thaiha.mp4",
}

# ─── ROI per video (y_min, y_max, x_min, x_max in normalized 0-1 coords)
# Exclude sidewalks / opposite lanes; calibrated from visual inspection
ROI_CONFIG = {"y": (0.05, 0.95), "x": (0.10, 0.70)  
}
# ──────────────────────────────────────────────────────────────────────────────


def load_model(device="cpu"):
    """Load YOLOv8 model, downloading weights if needed."""
    try:
        from ultralytics import YOLO
        print(f"  ⬇️  Loading YOLOv8 model: {MODEL_NAME} on {device.upper()} ...")
        model = YOLO(MODEL_NAME)
        print(f"  - Model loaded — {MODEL_NAME}")
        return model
    except Exception as e:
        print(f"  ❌ Failed to load model: {e}")
        sys.exit(1)


def is_in_sidewalk(bbox) -> bool:
    """
    CHANGE 1: Return True if the bounding-box centre falls inside SIDEWALK_ZONE.
    Uses cv2.pointPolygonTest — returns positive value when point is inside.
    """
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    result = cv2.pointPolygonTest(SIDEWALK_ZONE, (float(cx), float(cy)), False)
    return result >= 0

roi_pts = []

def _mouse_callback(event, x, y, flags, param):
    """Handles mouse clicks for ROI selection."""
    global roi_pts
    frame_copy = param['frame'].copy()

    # Left click to add a point
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(roi_pts) < 4:
            roi_pts.append((x, y))

    # Draw points and connecting lines
    for i in range(len(roi_pts)):
        cv2.circle(frame_copy, roi_pts[i], 5, (0, 0, 255), -1)
        if i > 0:
            cv2.line(frame_copy, roi_pts[i-1], roi_pts[i], (0, 255, 0), 2)
    
    # Close the polygon visually if 4 points are selected
    if len(roi_pts) == 4:
        cv2.line(frame_copy, roi_pts[3], roi_pts[0], (0, 255, 0), 2)

    # UI Instructions
    cv2.putText(frame_copy, "Click 4 points to define ROI.", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame_copy, "Press 'r' to reset | 'c' to confirm early", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Select ROI", frame_copy)

def select_roi_interactive(video_path):
    """Displays the first frame and waits for user to define a polygon ROI."""
    global roi_pts
    roi_pts = []

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("  ❌ Could not read video for ROI selection.")
        return None

    cv2.namedWindow("Select ROI")
    param = {'frame': frame}
    cv2.setMouseCallback("Select ROI", _mouse_callback, param)
    
    # Trigger initial draw
    _mouse_callback(0, 0, 0, 0, param)

    while True:
        key = cv2.waitKey(1) & 0xFF
        # Press 'r' to reset points
        if key == ord('r'):
            roi_pts = []
            _mouse_callback(0, 0, 0, 0, param)
        
        # Press 'c' to confirm early, or auto-confirm at 4 points
        elif key == ord('c') or len(roi_pts) == 4:
            if len(roi_pts) == 4:
                _mouse_callback(0, 0, 0, 0, param) # Render final line
                cv2.waitKey(600) # Pause briefly to let user see the closed shape
            break

    cv2.destroyWindow("Select ROI")

    if len(roi_pts) >= 3:
        print(f"  - ROI selected with {len(roi_pts)} points.")
        return np.array(roi_pts, dtype=np.int32)
    else:
        print("  ⚠️ Invalid ROI selected (needs at least 3 points). Using full frame.")
        return None

def detect_video(model, video_name, video_path, device="cpu"):
    """
    Run YOLOv8 on every frame of a video.
    Returns a DataFrame of raw detections.
    """
    print(f"\n{'─'*50}")
    print(f"  Processing: {video_name}")
    print(f"  Path: {video_path}")

    print("  ℹ️ Opening interactive ROI window...")
    interactive_roi_poly = select_roi_interactive(video_path)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open video: {video_path}")
        return None

    fps        = cap.get(cv2.CAP_PROP_FPS)
    frame_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps

    print(f"  Video info: {frame_w}×{frame_h}, {fps:.1f}fps, "
          f"{total_frames} frames, {duration_s:.1f}s")

    rows  = []
    frame_id = 0
    t0 = time.time()

    # Process every frame (use stride=2 for speed if needed)
    STRIDE = 1  # Set to 2 to halve processing time at cost of temporal resolution

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % STRIDE != 0:
            frame_id += 1
            continue

        try:
            results = model.predict(
                frame,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                imgsz=IMGSZ,
                device=device,
                classes=list(VEHICLE_CLASSES.keys()),
                verbose=False,
            )[0]
        except Exception as e:
            print(f"  ⚠️  Frame {frame_id} inference error: {e}")
            frame_id += 1
            continue

        for box in results.boxes:
            cls_id  = int(box.cls[0])
            conf    = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox    = [x1, y1, x2, y2]

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # MODIFIED: Use the interactive polygon to filter detections
            if interactive_roi_poly is not None:
                # cv2.pointPolygonTest returns < 0 if the point is outside the polygon
                if cv2.pointPolygonTest(interactive_roi_poly, (float(cx), float(cy)), False) < 0:
                    continue

            # CHANGE 1: Skip vehicles whose centre is inside the sidewalk zone.
            if is_in_sidewalk(bbox):
                continue

            rows.append({
                "video":      video_name,
                "frame_id":   frame_id,
                "timestamp_s": frame_id / fps,
                "class_id":   cls_id,
                "class_name": VEHICLE_CLASSES.get(cls_id, "unknown"),
                "conf":       round(conf, 4),
                "x1": round(x1, 1), "y1": round(y1, 1),
                "x2": round(x2, 1), "y2": round(y2, 1),
                "cx": round((x1 + x2) / 2, 1),
                "cy": round((y1 + y2) / 2, 1),
                "width_px":  round(x2 - x1, 1),
                "height_px": round(y2 - y1, 1),
                "area_px":   round((x2 - x1) * (y2 - y1), 1),
            })

            # CHANGE 3: Draw bounding box and label on the live frame.
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            label = f"{VEHICLE_CLASSES.get(cls_id, 'unknown')} {conf:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # CHANGE 3: Display the annotated frame in a live window.
        cv2.imshow("Traffic Analysis", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_id += 1

        # Progress logging every 50 frames
        if frame_id % 50 == 0:
            elapsed = time.time() - t0
            pct = frame_id / total_frames * 100
            fps_proc = frame_id / elapsed if elapsed > 0 else 0
            n_det = len(rows)
            print(f"    Frame {frame_id:4d}/{total_frames} "
                  f"({pct:5.1f}%) — {fps_proc:.1f}fps proc — {n_det} detections so far")

    cap.release()
    # CHANGE 3: Close the display window after processing ends.
    cv2.destroyAllWindows()
    elapsed = time.time() - t0

    df = pd.DataFrame(rows)

    if df.empty:
        print(f"  ⚠️  No detections found in {video_name}")
        return df

    # ── Summary stats
    total_det = len(df)
    by_class  = df["class_name"].value_counts().to_dict()
    frames_with_det = df["frame_id"].nunique()

    print(f"\n  - Detection complete for {video_name}")
    print(f"     Total detections : {total_det}")
    print(f"     Frames processed : {total_frames} ({frames_with_det} had detections)")
    print(f"     Class breakdown  : {by_class}")
    print(f"     Processing time  : {elapsed:.1f}s ({total_frames/elapsed:.1f} fps)")
    print(f"     Avg det/frame    : {total_det/max(frames_with_det,1):.1f}")

    return df


def main():
    print("=" * 60)
    print("STEP 2 — Vehicle Detection (YOLOv8)")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load device preference from Step 1
    device = "cpu"
    try:
        with open("output/device.txt") as f:
            device = f.read().strip()
    except FileNotFoundError:
        print("  ℹ️  device.txt not found — defaulting to CPU")

    print(f"\n  Compute device: {device.upper()}")

    model = load_model(device)

    # CHANGE 2: Process a single video defined by INPUT_VIDEO_PATH.
    video_path = INPUT_VIDEO_PATH
    name = Path(video_path).stem
    if not os.path.exists(video_path):
        print(f"  ❌ Skipping {name} — file not found: {video_path}")
        return
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open("./output/active_video.txt", "w") as f:
        f.write(name)

    df = detect_video(model, name, video_path, device)
    if df is not None and not df.empty:
        out_path = os.path.join(OUTPUT_DIR, f"detections_{name}.csv")
        df.to_csv(out_path, index=False)
        print(f"     Saved → {out_path}")

    print("\n" + "=" * 60)
    print("- STEP 2 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
