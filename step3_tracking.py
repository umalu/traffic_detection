#!/usr/bin/env python3
"""
STEP 3 — Vehicle Tracking (ByteTrack / SORT)
Theo dõi phương tiện qua nhiều khung hình
Implements ByteTrack-compatible tracker using Kalman Filter + IoU matching
Output: tracks_{video}.csv per video
"""

import cv2
import numpy as np
import pandas as pd
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
DETECTION_DIR   = "./output/detections"
OUTPUT_DIR      = "./output/tracks"
VIDEO_DIR       = "./videos"

# ByteTrack hyperparameters
TRACK_THRESH    = 0.15   # Detection confidence to start track
HIGH_THRESH     = 0.40   # High confidence detections (first association)
MATCH_THRESH    = 0.50   # IoU threshold for matching (higher = stricter)
MAX_AGE         = 50     # Frames to keep lost track alive
MIN_HITS        = 2      # Minimum hits before track is confirmed
try:
    with open("./output/active_video.txt", "r") as f:
        VIDEOS = [f.read().strip()]
except FileNotFoundError:
    print("  ⚠️  active_video.txt not found. Please run Step 2 first.")
    VIDEOS = []
# ──────────────────────────────────────────────────────────────────────────────


# ─── KALMAN FILTER BOX TRACKER ────────────────────────────────────────────────
class KalmanBoxTracker:
    """
    Represents a single tracked object using Kalman filtering.
    State: [x, y, s, r, dx, dy, ds]
    where (x,y)=centre, s=scale(area), r=aspect ratio, d*=velocities
    """
    count = 0

    def __init__(self, bbox: List[float], class_id: int, class_name: str):
        from filterpy.kalman import KalmanFilter

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]
        ], dtype=float)
        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]
        ], dtype=float)
        self.kf.R[2:, 2:] *= 10.    # Measurement noise
        self.kf.P[4:, 4:] *= 1000.  # Covariance for unobserved velocity
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = self._bbox_to_z(bbox)
        self.time_since_update = 0
        self.id                = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history           = []
        self.hits              = 1
        self.hit_streak        = 1
        self.age               = 1
        self.class_id          = class_id
        self.class_name        = class_name
        self.trajectory        = [self._get_centre(bbox)]
        self.entry_frame       = None   # set by tracker
        self.last_frame        = None
        self.confidences       = []

    @staticmethod
    def _bbox_to_z(bbox):
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.
        y = bbox[1] + h / 2.
        s = w * h
        r = w / float(h) if h != 0 else 1.0
        return np.array([[x], [y], [s], [r]], dtype=float)

    @staticmethod
    def _z_to_bbox(x, score=None):
        w = np.sqrt(abs(x[2] * x[3]))
        h = x[2] / w if w != 0 else 0
        b = [x[0] - w/2., x[1] - h/2., x[0] + w/2., x[1] + h/2.]
        if score is None:
            return np.array(b)
        return np.array([b[0], b[1], b[2], b[3], score])

    @staticmethod
    def _get_centre(bbox):
        return ((bbox[0] + bbox[2]) / 2., (bbox[1] + bbox[3]) / 2.)

    def predict(self):
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        self.history.append(self._z_to_bbox(self.kf.x))
        return self.history[-1]

    def update(self, bbox: List[float], conf: float):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))
        self.trajectory.append(self._get_centre(bbox))
        self.confidences.append(conf)

    def get_state(self):
        return self._z_to_bbox(self.kf.x)


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Compute IoU matrix between two sets of boxes [N,4] and [M,4]."""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_test = ((bb_test[..., 2] - bb_test[..., 0]) *
                 (bb_test[..., 3] - bb_test[..., 1]))
    area_gt   = ((bb_gt[..., 2]  - bb_gt[..., 0]) *
                 (bb_gt[..., 3]  - bb_gt[..., 1]))
    iou = inter / (area_test + area_gt - inter + 1e-7)
    return iou


def associate_detections(detections, trackers, iou_threshold=0.3):
    """
    Hungarian algorithm matching of detections to existing tracks.
    Returns (matches, unmatched_dets, unmatched_trks).
    """
    if len(trackers) == 0:
        return np.empty((0,2), dtype=int), np.arange(len(detections)), np.empty((0,5), dtype=int)

    iou_matrix = iou_batch(detections, trackers)

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matched_indices = np.stack([row_ind, col_ind], axis=1)
    else:
        matched_indices = np.empty(shape=(0,2))

    unmatched_det = [d for d in range(len(detections))
                     if d not in matched_indices[:, 0]] if len(matched_indices) > 0 else list(range(len(detections)))
    unmatched_trk = [t for t in range(len(trackers))
                     if t not in matched_indices[:, 1]] if len(matched_indices) > 0 else []

    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_det.append(m[0])
            unmatched_trk.append(m[1])
        else:
            matches.append(m.reshape(1,2))

    matches = np.concatenate(matches, axis=0) if len(matches) > 0 else np.empty((0,2), dtype=int)
    return matches, np.array(unmatched_det), np.array(unmatched_trk)


class SORT:
    """SORT tracker (Simple Online and Realtime Tracking)."""

    def __init__(self, max_age=MAX_AGE, min_hits=MIN_HITS, iou_threshold=MATCH_THRESH):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers      = []
        self.frame_count   = 0
        KalmanBoxTracker.count = 0  # Reset global ID counter per video

    def update(self, dets: np.ndarray, frame_id: int) -> List[Dict]:
        """
        dets: np.ndarray shape [N, 7] = [x1,y1,x2,y2,conf,class_id,class_name_idx]
        Returns list of active tracks with their states.
        """
        self.frame_count += 1

        # Predict all trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[:4].flatten()
            trks[t, :] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)

        trks = np.delete(trks, to_del, axis=0)
        for t in reversed(to_del):
            self.trackers.pop(t)

        # Match detections to trackers
        det_boxes = dets[:, :4] if len(dets) > 0 else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = associate_detections(
            det_boxes, trks, self.iou_threshold)

        # Update matched trackers
        for m in matched:
            det = dets[m[0]]
            self.trackers[m[1]].update(det[:4].tolist(), float(det[4]))
            self.trackers[m[1]].last_frame = frame_id

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            det = dets[i]
            trk = KalmanBoxTracker(det[:4].tolist(), int(det[5]), str(int(det[5])))
            trk.entry_frame = frame_id
            trk.last_frame  = frame_id
            self.trackers.append(trk)

        # Build output
        active = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[:4]
            if (trk.time_since_update < 1 and
                    (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)):
                active.append({
                    "track_id":   trk.id,
                    "frame_id":   frame_id,
                    "class_id":   trk.class_id,
                    "class_name": trk.class_name,
                    "x1": d[0], "y1": d[1], "x2": d[2], "y2": d[3],
                    "cx": (d[0]+d[2])/2, "cy": (d[1]+d[3])/2,
                    "hits": trk.hits,
                })
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return active


CLASS_NAME_MAP = {
    "bicycle":   1,
    "car":       2,
    "motorbike": 3,
    "bus":       5,
    "truck":     7,
}

def track_video(video_name: str, fps: float) -> Optional[pd.DataFrame]:
    """Load per-video detections and run SORT tracker."""
    det_path = os.path.join(DETECTION_DIR, f"detections_{video_name}.csv")
    if not os.path.exists(det_path):
        print(f"  ❌ Detection file not found: {det_path}")
        return None

    df_det = pd.read_csv(det_path)
    print(f"\n  Tracking: {video_name}")
    print(f"  Detections loaded: {len(df_det)} rows")

    tracker = SORT()
    all_tracks = []
    frame_ids = sorted(df_det["frame_id"].unique())

    t0 = time.time()

    for i, fid in enumerate(frame_ids):
        frame_dets = df_det[df_det["frame_id"] == fid]

        # Build detection matrix [x1,y1,x2,y2,conf,class_id,class_name_idx]
        dets_arr = []
        for _, row in frame_dets.iterrows():
            cls_id = CLASS_NAME_MAP.get(row["class_name"], 0)
            dets_arr.append([
                row["x1"], row["y1"], row["x2"], row["y2"],
                row["conf"], cls_id, cls_id
            ])

        dets_np = np.array(dets_arr, dtype=float) if dets_arr else np.empty((0, 7))
        active = tracker.update(dets_np, fid)

        for t in active:
            t["video"]        = video_name
            t["timestamp_s"]  = fid / fps
            t["class_name"]   = {v: k for k, v in CLASS_NAME_MAP.items()}.get(t["class_id"], "unknown")
            all_tracks.append(t)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"    Frame {fid:4d} — active tracks: {len(active):3d} — "
                  f"elapsed: {elapsed:.1f}s")

    df_tracks = pd.DataFrame(all_tracks)

    if df_tracks.empty:
        print(f"  ⚠️  No tracks produced for {video_name}")
        return df_tracks

    # ── Track-level summary
    track_summary = (df_tracks.groupby("track_id")
                     .agg(
                         class_name =("class_name", "first"),
                         entry_frame=("frame_id",  "min"),
                         exit_frame =("frame_id",  "max"),
                         n_frames   =("frame_id",  "count"),
                     )
                     .reset_index())
    track_summary["duration_s"] = (
        (track_summary["exit_frame"] - track_summary["entry_frame"]) / fps
    )

    n_tracks      = len(track_summary)
    mean_dur      = track_summary["duration_s"].mean()
    class_counts  = track_summary["class_name"].value_counts().to_dict()
    elapsed       = time.time() - t0

    print(f"\n  - Tracking complete — {video_name}")
    print(f"     Total track IDs  : {n_tracks}")
    print(f"     Mean track dur.  : {mean_dur:.2f}s")
    print(f"     Classes          : {class_counts}")
    print(f"     Processing time  : {elapsed:.1f}s")

    return df_tracks


def main():
    print("=" * 60)
    print("STEP 3 — Vehicle Tracking (SORT)")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load FPS from video headers for accurate time conversion
    fps_map = {}
    for name in VIDEOS:
        vpath = os.path.join(VIDEO_DIR, f"{name}.mp4")
        try:
            cap = cv2.VideoCapture(vpath)
            fps_map[name] = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
        except Exception:
            fps_map[name] = 25.0
        print(f"  {name}: {fps_map[name]:.1f} fps")

    all_tracks = []
    for name in VIDEOS:
        df = track_video(name, fps_map[name])
        if df is not None and not df.empty:
            out_path = os.path.join(OUTPUT_DIR, f"tracks_{name}.csv")
            df.to_csv(out_path, index=False)
            print(f"     Saved → {out_path}")
            all_tracks.append(df)

    if all_tracks:
        combined = pd.concat(all_tracks, ignore_index=True)
        combined.to_csv(os.path.join(OUTPUT_DIR, "tracks_all.csv"), index=False)
        print(f"\n  - Combined tracks saved → output/tracks/tracks_all.csv")
        print(f"     Total track-frames: {len(combined)}")

    print("\n" + "=" * 60)
    print("- STEP 3 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
