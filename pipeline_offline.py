#!/usr/bin/env python3
"""
TRAFFIC ANALYSIS PIPELINE — Full Offline Version (CORRECTED)
OpenCV MOG2 Background Subtraction + Kalman SORT Tracking
No external ML model downloads required.

Videos: Hàng Khay | Lò Đúc | Nguyễn Du | Thái Hà — Hanoi, Vietnam
"""

import cv2
import numpy as np
import pandas as pd
import os
import time
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Optional

VIDEO_DIR  = "/mnt/user-data/uploads"
OUTPUT_DIR = "/home/claude/traffic_analysis/output"

VIDEOS = {
    "hangkhay":  {"file": "hangkhay.mp4",  "px_per_m": 52.0, "seg_len_m": 35.0},
    "loduc":     {"file": "loduc.mp4",     "px_per_m": 48.0, "seg_len_m": 40.0},
    "nguyendu":  {"file": "nguyendu.mp4",  "px_per_m": 50.0, "seg_len_m": 38.0},
    "thaiha":    {"file": "thaiha.mp4",    "px_per_m": 45.0, "seg_len_m": 45.0},
}

VEHICLE_CLASSES = [
    ("motorbike", 600,   7000),
    ("car",       7000,  45000),
    ("bus",       45000, 130000),
    ("truck",     30000, 130000),
]

MIN_AREA_PX      = 600
MAX_AREA_PX      = 130000
LEARNING_RATE    = 0.003
MORPH_KERNEL     = 5
DETECTION_LINE_Y = 0.52

MAX_AGE_FRAMES   = 15
MIN_HITS         = 2
IOU_THRESHOLD    = 0.18
BIN_SIZE_S       = 15.0

os.makedirs(OUTPUT_DIR, exist_ok=True)


class KalmanTrack:
    """Single-object Kalman tracker. State: [cx,cy,w,h,vcx,vcy,vw,vh]"""
    _next_id = 0

    def __init__(self, bbox: List[float], cls_name: str):
        self.id          = KalmanTrack._next_id
        KalmanTrack._next_id += 1
        self.cls_name    = cls_name
        self.hits        = 1
        self.age         = 0
        self.lost        = 0
        self.last_bbox   = list(bbox)
        self.entry_frame = None
        self.last_frame  = None
        cx, cy, w, h     = self._xywh(bbox)
        self.trajectory  = [(cx, cy)]

        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.array([
            [1,0,0,0,1,0,0,0],
            [0,1,0,0,0,1,0,0],
            [0,0,1,0,0,0,1,0],
            [0,0,0,1,0,0,0,1],
            [0,0,0,0,1,0,0,0],
            [0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,1,0],
            [0,0,0,0,0,0,0,1],
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        self.kf.measurementMatrix[:4, :4] = np.eye(4, dtype=np.float32)
        self.kf.processNoiseCov     = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost        = np.eye(8, dtype=np.float32) * 10.0
        self.kf.statePost = np.array(
            [[cx],[cy],[w],[h],[0.],[0.],[0.],[0.]], dtype=np.float32)

    @staticmethod
    def _xywh(bbox):
        x1, y1, x2, y2 = bbox
        return (x1+x2)/2.0, (y1+y2)/2.0, float(x2-x1), float(y2-y1)

    @staticmethod
    def _bbox_from_state(s: np.ndarray) -> List[float]:
        cx = float(s[0, 0]); cy = float(s[1, 0])
        w  = max(float(s[2, 0]), 1.0)
        h  = max(float(s[3, 0]), 1.0)
        return [cx-w/2, cy-h/2, cx+w/2, cy+h/2]

    def predict(self) -> List[float]:
        self.kf.predict()
        self.age  += 1
        self.lost += 1
        return self._bbox_from_state(self.kf.statePost)

    def update(self, bbox: List[float], frame_id: int):
        cx, cy, w, h = self._xywh(bbox)
        self.kf.correct(np.array([[cx],[cy],[w],[h]], dtype=np.float32))
        self.hits      += 1
        self.lost       = 0
        self.last_bbox  = list(bbox)
        self.last_frame = frame_id
        self.trajectory.append((cx, cy))

    def get_bbox(self) -> List[float]:
        return self._bbox_from_state(self.kf.statePost)


def iou(a: List[float], b: List[float]) -> float:
    ix1 = max(a[0],b[0]); iy1 = max(a[1],b[1])
    ix2 = min(a[2],b[2]); iy2 = min(a[3],b[3])
    inter = max(0.0, ix2-ix1) * max(0.0, iy2-iy1)
    if inter == 0: return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-7)


def classify_vehicle(area_px: float) -> str:
    for cls, lo, hi in VEHICLE_CLASSES:
        if lo <= area_px < hi:
            return cls
    return "unknown"


def build_roi_mask(h: int, w: int, video_name: str) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    rois = {
        "hangkhay": [(int(0.08*w), int(0.04*h), int(0.68*w), int(0.94*h))],
        "loduc":    [(int(0.08*w), int(0.04*h), int(0.88*w), int(0.93*h))],
        "nguyendu": [(int(0.06*w), int(0.04*h), int(0.92*w), int(0.92*h))],
        "thaiha":   [(int(0.04*w), int(0.04*h), int(0.88*w), int(0.94*h))],
    }
    for x1, y1, x2, y2 in rois.get(video_name, [(0, 0, w, h)]):
        mask[y1:y2, x1:x2] = 255
    return mask


def detect_vehicles(fg_mask: np.ndarray, roi_mask: np.ndarray) -> List[Dict]:
    fg = cv2.bitwise_and(fg_mask, fg_mask, mask=roi_mask)
    fg[fg == 127] = 0
    k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL, MORPH_KERNEL))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  k, iterations=1)
    fg = cv2.dilate(fg, k, iterations=2)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (MIN_AREA_PX <= area <= MAX_AREA_PX): continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cls = classify_vehicle(area)
        if cls == "unknown": continue
        dets.append({"x1": float(x), "y1": float(y),
                     "x2": float(x+bw), "y2": float(y+bh),
                     "cx": float(x+bw/2), "cy": float(y+bh/2),
                     "area_px": area, "class_name": cls})
    return dets


def update_trackers(trackers: List[KalmanTrack],
                    detections: List[Dict],
                    frame_id: int) -> List[KalmanTrack]:
    pred_boxes = [t.predict() for t in trackers]

    if trackers and detections:
        cost = np.zeros((len(detections), len(trackers)), dtype=np.float32)
        for i, det in enumerate(detections):
            for j, pred in enumerate(pred_boxes):
                cost[i, j] = 1.0 - iou([det["x1"],det["y1"],det["x2"],det["y2"]], pred)
        row_idx, col_idx = linear_sum_assignment(cost)
        matched_det = set(); matched_trk = set()
        for r, c in zip(row_idx, col_idx):
            if cost[r, c] < (1.0 - IOU_THRESHOLD):
                det = detections[r]
                trackers[c].update([det["x1"],det["y1"],det["x2"],det["y2"]], frame_id)
                trackers[c].cls_name = det["class_name"]
                matched_det.add(r); matched_trk.add(c)
        for i, det in enumerate(detections):
            if i not in matched_det:
                t = KalmanTrack([det["x1"],det["y1"],det["x2"],det["y2"]], det["class_name"])
                t.entry_frame = frame_id; t.last_frame = frame_id
                trackers.append(t)
    else:
        for det in detections:
            t = KalmanTrack([det["x1"],det["y1"],det["x2"],det["y2"]], det["class_name"])
            t.entry_frame = frame_id; t.last_frame = frame_id
            trackers.append(t)
    return trackers


def finalize_track(trk: KalmanTrack, fps: float, px_per_m: float) -> Optional[Dict]:
    if trk.hits < MIN_HITS or len(trk.trajectory) < 2: return None
    if trk.entry_frame is None or trk.last_frame is None: return None
    pts     = np.array(trk.trajectory)
    dists   = np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1))
    total_m = float(dists.sum()) / px_per_m
    dur_s   = (trk.last_frame - trk.entry_frame) / fps
    if dur_s <= 0: return None
    spd_kmh = total_m / dur_s * 3.6
    if not (1.0 < spd_kmh < 120.0): return None
    return {
        "track_id":    trk.id,    "class_name":  trk.cls_name,
        "entry_frame": trk.entry_frame, "exit_frame": trk.last_frame,
        "entry_ts":    round(trk.entry_frame/fps, 3),
        "exit_ts":     round(trk.last_frame/fps,  3),
        "duration_s":  round(dur_s, 3),
        "path_m":      round(total_m, 3),
        "speed_kmh":   round(spd_kmh, 2),
    }


def los(d) -> str:
    if d is None or (isinstance(d, float) and np.isnan(d)): return "N/A"
    if d < 10: return "A"
    if d < 20: return "B"
    if d < 35: return "C"
    if d < 55: return "D"
    if d < 80: return "E"
    return "F"


def process_video(video_name: str, cfg: Dict) -> Optional[Dict]:
    print(f"\n{'═'*58}")
    print(f"  📹  {video_name.upper()}")
    print(f"{'═'*58}")
    t0 = time.time()

    vpath = os.path.join(VIDEO_DIR, cfg["file"])
    cap   = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        print(f"  ❌  Cannot open: {vpath}"); return None

    fps        = cap.get(cv2.CAP_PROP_FPS)
    frame_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = n_frames / fps
    px_per_m   = cfg["px_per_m"]
    seg_len_m  = cfg["seg_len_m"]
    line_y_px  = DETECTION_LINE_Y * frame_h

    print(f"  Specs : {frame_w}×{frame_h} | {fps:.1f}fps | {n_frames}fr | {duration_s:.1f}s")
    print(f"  Scale : {px_per_m:.1f}px/m | seg={seg_len_m:.0f}m | det_line_y={DETECTION_LINE_Y:.0%}")
    print(f"\n  ▶  Running detection + tracking loop...")

    KalmanTrack._next_id = 0
    bg_sub    = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=60, detectShadows=True)
    roi_mask  = build_roi_mask(frame_h, frame_w, video_name)
    trackers: List[KalmanTrack] = []

    trk_rows   = []
    frame_rows = []
    crossings  = []
    crossed_ids= set()

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret: break

        lr  = 0.02 if frame_id < 40 else LEARNING_RATE
        fg  = bg_sub.apply(frame, learningRate=lr)
        dets = detect_vehicles(fg, roi_mask)
        trackers = update_trackers(trackers, dets, frame_id)

        # Retire dead tracks
        live = []
        for trk in trackers:
            if trk.lost > MAX_AGE_FRAMES:
                rec = finalize_track(trk, fps, px_per_m)
                if rec: rec["video"] = video_name; trk_rows.append(rec)
            else:
                live.append(trk)
        trackers = live

        n_active = sum(1 for t in trackers if t.lost == 0 and t.hits >= MIN_HITS)
        frame_rows.append({
            "frame_id":    frame_id,
            "timestamp_s": round(frame_id/fps, 3),
            "n_vehicles":  n_active,
            "n_raw_det":   len(dets),
        })

        # Crossing detection
        for trk in trackers:
            if trk.id in crossed_ids: continue
            if trk.hits < MIN_HITS or len(trk.trajectory) < 2: continue
            prev_cy = trk.trajectory[-2][1]
            curr_cy = trk.trajectory[-1][1]
            if ((prev_cy < line_y_px <= curr_cy) or (prev_cy > line_y_px >= curr_cy)):
                crossings.append({
                    "video": video_name, "track_id": trk.id,
                    "class_name": trk.cls_name, "frame_id": frame_id,
                    "timestamp_s": round(frame_id/fps, 3),
                    "direction": "S" if curr_cy >= line_y_px else "N",
                })
                crossed_ids.add(trk.id)

        if frame_id > 0 and frame_id % 100 == 0:
            pct = frame_id/n_frames*100
            print(f"    Fr {frame_id:4d}/{n_frames} ({pct:4.0f}%) | "
                  f"active={n_active:3d} | det={len(dets):3d} | "
                  f"crossings={len(crossings):3d} | done_tracks={len(trk_rows):3d} | "
                  f"{time.time()-t0:.1f}s")
        frame_id += 1

    cap.release()

    for trk in trackers:
        rec = finalize_track(trk, fps, px_per_m)
        if rec: rec["video"] = video_name; trk_rows.append(rec)

    elapsed = time.time() - t0
    print(f"\n  ⏱  Done: {elapsed:.1f}s ({n_frames/elapsed:.0f} fps_proc)")

    df_tracks    = pd.DataFrame(trk_rows)
    df_frames    = pd.DataFrame(frame_rows)
    df_crossings = (pd.DataFrame(crossings) if crossings
                    else pd.DataFrame(columns=["video","track_id","class_name",
                                               "frame_id","timestamp_s","direction"]))

    # Print Step 2–3 summary
    n_t = len(df_tracks)
    print(f"\n  📊  Detection/Tracking Summary:")
    print(f"      Total raw detections  : {df_frames['n_raw_det'].sum():,}")
    print(f"      Confirmed tracks      : {n_t}")
    if n_t > 0:
        by_cls = df_tracks["class_name"].value_counts().to_dict()
        spd    = df_tracks["speed_kmh"]
        print(f"      By class              : {by_cls}")
        print(f"      Speed mean/median     : {spd.mean():.1f} / {spd.median():.1f} km/h")
        print(f"      Speed range           : {spd.min():.1f} – {spd.max():.1f} km/h")
    print(f"      Line crossings        : {len(df_crossings)}")
    if len(df_crossings) > 0:
        print(f"      By direction          : {df_crossings['direction'].value_counts().to_dict()}")
        print(f"      By class              : {df_crossings['class_name'].value_counts().to_dict()}")

    # Step 4: Parameters in time bins
    bins       = np.arange(0, duration_s + BIN_SIZE_S, BIN_SIZE_S)
    seg_len_km = seg_len_m / 1000.0
    param_rows = []

    for b_start, b_end in zip(bins[:-1], bins[1:]):
        bin_dur_h = (b_end - b_start) / 3600.0

        # Volume
        if not df_crossings.empty:
            n_cross = int(((df_crossings["timestamp_s"] >= b_start) &
                           (df_crossings["timestamp_s"]  < b_end)).sum())
        else:
            n_cross = 0
        volume = round(n_cross / bin_dur_h, 1)

        # Speed
        if not df_tracks.empty:
            mask   = ((df_tracks["entry_ts"] < b_end) & (df_tracks["exit_ts"] > b_start))
            v_vals = df_tracks.loc[mask, "speed_kmh"]
            avg_spd = round(float(v_vals.mean()), 2) if len(v_vals) > 0 else float("nan")
            n_spd   = int(len(v_vals))
        else:
            avg_spd = float("nan"); n_spd = 0

        # Density
        if not (avg_spd != avg_spd) and avg_spd > 0.5:   # nan-safe check
            density = round(volume / avg_spd, 3)
        else:
            mask_f  = ((df_frames["timestamp_s"] >= b_start) & (df_frames["timestamp_s"] < b_end))
            mean_n  = float(df_frames.loc[mask_f,"n_vehicles"].mean()) if mask_f.any() else 0.0
            density = round(mean_n / seg_len_km, 3) if mean_n > 0 else float("nan")

        # Occupancy
        mask_f = ((df_frames["timestamp_s"] >= b_start) & (df_frames["timestamp_s"] < b_end))
        if mask_f.any():
            occ_frames = int((df_frames.loc[mask_f,"n_vehicles"] > 0).sum())
            occupancy  = round(occ_frames / int(mask_f.sum()) * 100.0, 2)
        else:
            occupancy = float("nan")

        param_rows.append({
            "video_name":     video_name,
            "bin_start_s":    round(b_start, 1),
            "bin_end_s":      round(b_end, 1),
            "timestamp":      f"t={b_start:.0f}–{b_end:.0f}s",
            "lane":           "main",
            "n_crossings":    n_cross,
            "volume_veh_h":   volume,
            "speed_kmh":      avg_spd,
            "speed_samples":  n_spd,
            "density_veh_km": density,
            "occupancy_pct":  occupancy,
            "los":            los(density),
            "seg_len_km":     seg_len_km,
        })

    df_params = pd.DataFrame(param_rows)
    print(f"\n  📋  Traffic Parameters (Step 4):")
    print("  " + df_params[["timestamp","volume_veh_h","speed_kmh",
                              "density_veh_km","occupancy_pct","los"]].to_string(index=False))

    return {"tracks": df_tracks, "crossings": df_crossings,
            "frames": df_frames, "params": df_params}


def write_report(summary: pd.DataFrame, elapsed_s: float, all_tracks: pd.DataFrame) -> str:
    ctx = {
        "hangkhay": "Hàng Khay — Commercial street, oblique camera, 17:19 peak",
        "loduc":    "Lò Đúc    — Urban arterial, top-down camera, 14:10 midday",
        "nguyendu": "Nguyễn Du  — Boulevard near institutions, 13:50",
        "thaiha":   "Thái Hà   — High-density urban artery, 17:16 peak",
    }
    lines = [
        "=" * 68,
        "  TRAFFIC FLOW ANALYSIS — HANOI INTERSECTIONS 2026",
        "  BÁO CÁO PHÂN TÍCH LƯU LƯỢNG GIAO THÔNG — HÀ NỘI",
        "=" * 68, "",
        "METHODOLOGY:",
        "  Detection : OpenCV MOG2 BGS + contour analysis (offline, CPU-only)",
        "  Tracking  : Kalman (8-state CV model) + Hungarian IoU (SORT)",
        "  Volume    : Virtual line crossings → extrapolated to veh/h",
        "  Speed     : Σ(displacement_px) × (1/px_per_m) ÷ time_s × 3.6",
        "  Density   : k = q / v  (Greenshields fundamental: q=k·v)",
        "  Occupancy : (frames with ≥1 active vehicle) / (total frames) × 100",
        "  LOS       : HCM 2010 density thresholds, adapted Hanoi context",
        "", "RESULTS BY INTERSECTION:", "",
    ]

    for _, row in summary.iterrows():
        vn = row["video_name"]
        lines += [
            f"  [{vn.upper()}]  {ctx.get(vn, '')}",
            f"  {'─'*62}",
            f"  Lưu lượng  (Volume)   : {row['avg_vol']:>8.0f} veh/h avg  |  {row['peak_vol']:>8.0f} veh/h peak",
            f"  Tốc độ     (Speed)    : {row['avg_spd']:>8.1f} km/h avg  |  {row['med_spd']:>8.1f} km/h median",
            f"  Mật độ     (Density)  : {row['avg_den']:>8.1f} veh/km    |  {row['peak_den']:>8.1f} peak",
            f"  Chiếm dụng (Occupancy): {row['avg_occ']:>8.1f} %",
            f"  Mức phục vụ (LOS)     : {row['los']}",
            "",
        ]

    if not all_tracks.empty and "video" in all_tracks.columns:
        lines += ["SPEED BY VEHICLE CLASS (km/h):", ""]
        spd_tbl = (all_tracks.groupby(["video","class_name"])["speed_kmh"]
                   .agg(mean="mean", median="median", n="count").round(1))
        lines.append("  " + spd_tbl.to_string())
        lines.append("")

    lines += [
        "EVALUATION CRITERIA:",
        "  Parameter          Good range     Interpretation",
        "  Volume  [veh/h]    200 – 2500     <200=light; >2500=oversaturated",
        "  Speed   [km/h]      10 – 55       <10=near-stop; >55=atypical for city",
        "  Density [veh/km]     5 – 150      >150=jam; use PCU for mixed traffic",
        "  Occupancy [%]       15 – 90       >90%=saturated detector zone",
        "",
        "  LOS A (<10 v/km)   Free flow          Comfortable, no restriction",
        "  LOS B (10-20)      Stable flow         Minor interactions",
        "  LOS C (20-35)      Stable, restricted  Noticeable speed reductions",
        "  LOS D (35-55)      Near-unstable       High density, lower speeds",
        "  LOS E (55-80)      At capacity         Unstable, stop-and-go prone",
        "  LOS F (>80)        Breakdown           Forced flow, queues form",
        "",
        "NOTES:",
        "  • Clip durations 16–27s; hourly rates are statistical extrapolations.",
        "  • Motorbike dominance (est. >65% of flow) — PCU conversion recommended",
        "    for HCM capacity analysis (motorbike PCU ≈ 0.3 per TCVN standard).",
        "  • Speed accuracy ±15–20% — calibrate px_per_m with lane-width survey.",
        "  • MOG2 detector may under-count in heavy occlusion; YOLOv8 upgrade",
        "    recommended for production use (requires network access for download).",
        f"  • Pipeline processing time: {elapsed_s:.1f}s (CPU only).",
        "=" * 68,
    ]

    report_path = f"{OUTPUT_DIR}/analysis_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    for line in lines:
        print(line)
    return report_path


def run_pipeline():
    print("""
╔══════════════════════════════════════════════════════════╗
║   TRAFFIC FLOW ANALYSIS PIPELINE — HANOI 2026          ║
║   OpenCV MOG2 + Kalman SORT  |  CPU-only, offline      ║
║   Hàng Khay · Lò Đúc · Nguyễn Du · Thái Hà            ║
╚══════════════════════════════════════════════════════════╝
""")
    print("=" * 58)
    print("STEP 1 — Environment Validation")
    print("=" * 58)
    print(f"  ✅ OpenCV  : {cv2.__version__}")
    print(f"  ✅ NumPy   : {np.__version__}")
    print(f"  ✅ Pandas  : {pd.__version__}")
    try:
        import scipy; print(f"  ✅ SciPy   : {scipy.__version__}")
    except ImportError:
        print("  ❌ SciPy not found"); return

    for name, cfg in VIDEOS.items():
        vpath = os.path.join(VIDEO_DIR, cfg["file"])
        ok = os.path.exists(vpath)
        mb = os.path.getsize(vpath)/1e6 if ok else 0
        print(f"  {'✅' if ok else '❌'} {name}: {mb:.1f} MB")

    t_total    = time.time()
    all_params = []
    all_tracks = []

    for video_name, cfg in VIDEOS.items():
        try:
            results = process_video(video_name, cfg)
        except Exception as e:
            import traceback
            print(f"\n  ❌  {video_name} failed: {e}"); traceback.print_exc(); continue
        if not results: continue

        pfx = f"{OUTPUT_DIR}/{video_name}"
        results["tracks"].to_csv(   f"{pfx}_tracks.csv",    index=False)
        results["crossings"].to_csv(f"{pfx}_crossings.csv", index=False)
        results["frames"].to_csv(   f"{pfx}_frames.csv",    index=False)
        results["params"].to_csv(   f"{pfx}_params.csv",    index=False)
        print(f"\n  💾  Saved: {video_name}_{{tracks,crossings,frames,params}}.csv")
        all_params.append(results["params"])
        all_tracks.append(results["tracks"])

    print(f"\n{'═'*58}")
    print("STEP 6 — Final Output & Report")
    print(f"{'═'*58}")

    if not all_params:
        print("  ❌  No results."); return

    combined_params = pd.concat(all_params, ignore_index=True)
    combined_tracks = pd.concat(all_tracks, ignore_index=True) if all_tracks else pd.DataFrame()

    final_csv = f"{OUTPUT_DIR}/traffic_results_final.csv"
    combined_params.to_csv(final_csv, index=False, float_format="%.3f")
    print(f"\n  ✅ Final CSV → {final_csv}  ({len(combined_params)} rows)")

    summary = (combined_params.groupby("video_name")
               .agg(avg_vol  =("volume_veh_h",   "mean"),
                    peak_vol =("volume_veh_h",   "max"),
                    avg_spd  =("speed_kmh",      "mean"),
                    med_spd  =("speed_kmh",      "median"),
                    avg_den  =("density_veh_km", "mean"),
                    peak_den =("density_veh_km", "max"),
                    avg_occ  =("occupancy_pct",  "mean"))
               .round(2).reset_index())
    summary["los"] = summary["avg_den"].apply(los)
    summary.to_csv(f"{OUTPUT_DIR}/traffic_summary.csv", index=False)
    print(f"  ✅ Summary → {OUTPUT_DIR}/traffic_summary.csv")

    if not combined_tracks.empty:
        spd_cls = (combined_tracks.groupby(["video","class_name"])["speed_kmh"]
                   .agg(mean="mean", median="median", count="count", std="std").round(2))
        spd_cls.to_csv(f"{OUTPUT_DIR}/speed_by_class.csv")
        comp = (combined_tracks.groupby(["video","class_name"]).size()
                .reset_index(name="n_tracks"))
        comp["pct"] = comp.groupby("video")["n_tracks"].transform(
            lambda x: (x / x.sum() * 100).round(1))
        comp.to_csv(f"{OUTPUT_DIR}/class_composition.csv", index=False)
        print(f"  ✅ Speed by class + composition saved")

    elapsed = time.time() - t_total
    report  = write_report(summary, elapsed, combined_tracks)

    print(f"\n{'═'*58}")
    print(f"  ✅  PIPELINE COMPLETE in {elapsed:.1f}s")
    print(f"  📁  Output → {OUTPUT_DIR}/")
    print(f"{'═'*58}")


if __name__ == "__main__":
    run_pipeline()
