#!/usr/bin/env python3
"""
STEP 4 — Traffic Parameter Computation
Tính toán các thông số giao thông:
  - Volume (lưu lượng)     : veh/h
  - Density (mật độ)       : veh/km
  - Speed (tốc độ)         : km/h
  - Occupancy (chiếm dụng) : %

Uses Greenshields fundamental relationship: q = k × v
"""

import cv2
import numpy as np
import pandas as pd
import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
TRACKS_DIR      = "./output/tracks"
OUTPUT_DIR      = "./output/parameters"
VIDEO_DIR       = "./videos"

# Time bin for aggregation (seconds)
BIN_SIZE_S      = 30   # 30s bins given short clips; extrapolate to veh/h

# Calibration: pixels per meter (from visual analysis of frame content)
# Lane width standard Vietnam: 3.5m. Estimated from vehicle widths & lane markings.
# These are calibrated per video after visual inspection.
PX_PER_METER = {
    "hangkhay": 25.0,   # camera ~8m high, oblique angle; car ~150px wide ≈ 1.8m → ~83px/m but foreshortened
    "loduc":    30.0,
    "nguyendu": 28.0,
    "thaiha":   27.0,
}

# Virtual detection line (y coordinate in pixels, normalized 0-1)
# Vehicles crossing this line are counted for volume
DETECTION_LINE = {
    "hangkhay": 0.45,
    "loduc":    0.45,
    "nguyendu": 0.45,
    "thaiha":   0.45,
}

# Road segment length visible in frame (meters, estimated from visible lane markings)
SEGMENT_LENGTH_M = {
    "hangkhay": 35.0,
    "loduc":    40.0,
    "nguyendu": 38.0,
    "thaiha":   45.0,
}

# Detection zone half-height around detection line (normalized)
OCCUPANCY_ZONE_H = 0.05   # ±5% frame height around detection line

try:
    with open("./output/active_video.txt", "r") as f:
        VIDEOS = [f.read().strip()]
except FileNotFoundError:
    print("  ⚠️  active_video.txt not found. Please run Step 2 first.")
    VIDEOS = []
# ──────────────────────────────────────────────────────────────────────────────


def load_video_meta(video_name: str) -> Dict:
    """Load FPS and frame dimensions from video file."""
    vpath = os.path.join(VIDEO_DIR, f"{video_name}.mp4")
    meta = {"fps": 25.0, "width": 1920, "height": 1080, "total_frames": 0}
    try:
        cap = cv2.VideoCapture(vpath)
        meta["fps"]          = cap.get(cv2.CAP_PROP_FPS)
        meta["width"]        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        meta["height"]       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta["total_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        meta["duration_s"]   = meta["total_frames"] / meta["fps"]
        cap.release()
    except Exception as e:
        print(f"  ⚠️  Could not read meta for {video_name}: {e}")
    return meta


def compute_speed(df_tracks: pd.DataFrame, meta: Dict, video_name: str) -> pd.DataFrame:
    """
    Compute per-track space-mean speed from trajectory displacement.
    Speed (m/s) = total_displacement_px × scale_px_m ÷ elapsed_seconds
    Returns DataFrame with track_id, class_name, speed_ms, speed_kmh
    """
    fps     = meta["fps"]
    scale   = 1.0 / PX_PER_METER.get(video_name, 28.0)   # m/px
    h       = meta["height"]
    records = []

    for tid, grp in df_tracks.groupby("track_id"):
        grp = grp.sort_values("frame_id")
        if len(grp) < 3:  # too short to estimate speed
            continue

        # Space-mean speed: total path length / total time
        cx = grp["cx"].values
        cy = grp["cy"].values
        dx = np.diff(cx)
        dy = np.diff(cy)
        disp_px  = np.sqrt(dx**2 + dy**2)
        total_px = disp_px.sum()

        frames_elapsed = grp["frame_id"].iloc[-1] - grp["frame_id"].iloc[0]
        if frames_elapsed < 1:
            continue
        time_s = frames_elapsed / fps

        speed_ms  = (total_px * scale) / time_s
        speed_kmh = speed_ms * 3.6

        # Filter outliers (motorbike max ~80 km/h; car max ~120 km/h in city unlikely)
        if speed_kmh > 120 or speed_kmh < 0.5:
            continue

        records.append({
            "track_id":    tid,
            "class_name":  grp["class_name"].iloc[0],
            "entry_frame": grp["frame_id"].iloc[0],
            "exit_frame":  grp["frame_id"].iloc[-1],
            "entry_ts":    grp["timestamp_s"].iloc[0],
            "exit_ts":     grp["timestamp_s"].iloc[-1],
            "duration_s":  time_s,
            "path_px":     round(total_px, 1),
            "path_m":      round(total_px * scale, 2),
            "speed_ms":    round(speed_ms, 3),
            "speed_kmh":   round(speed_kmh, 2),
        })

    return pd.DataFrame(records)


def detect_line_crossings(df_tracks: pd.DataFrame, meta: Dict,
                           video_name: str) -> pd.DataFrame:
    """
    Count vehicles crossing the virtual detection line.
    A vehicle crosses if its cy moves from above to below (or vice versa) the line.
    Returns DataFrame: track_id, cross_frame, cross_ts, class_name, direction
    """
    fps       = meta["fps"]
    h         = meta["height"]
    line_y_px = DETECTION_LINE.get(video_name, 0.55) * h
    crossings = []

    for tid, grp in df_tracks.groupby("track_id"):
        grp = grp.sort_values("frame_id")
        cy  = grp["cy"].values
        fids= grp["frame_id"].values
        ts  = grp["timestamp_s"].values
        cls = grp["class_name"].iloc[0]

        for i in range(1, len(cy)):
            above_prev = cy[i-1] < line_y_px
            above_curr = cy[i]   < line_y_px
            if above_prev != above_curr:   # crossed the line
                direction = "down" if above_prev else "up"
                crossings.append({
                    "track_id":    tid,
                    "class_name":  cls,
                    "cross_frame": int(fids[i]),
                    "cross_ts":    float(ts[i]),
                    "direction":   direction,
                })
                break  # count each track once

    return pd.DataFrame(crossings)


def compute_occupancy(df_tracks: pd.DataFrame, meta: Dict,
                       video_name: str, bin_s: float) -> pd.DataFrame:
    """
    Occupancy = fraction of time a detection zone is occupied.
    Zone: horizontal band around detection line ± OCCUPANCY_ZONE_H of frame height.
    """
    fps      = meta["fps"]
    h        = meta["height"]
    line_n   = DETECTION_LINE.get(video_name, 0.55)
    y_min_n  = line_n - OCCUPANCY_ZONE_H
    y_max_n  = line_n + OCCUPANCY_ZONE_H
    y_min_px = y_min_n * h
    y_max_px = y_max_n * h

    total_dur_s = meta["duration_s"]
    bins = np.arange(0, total_dur_s + bin_s, bin_s)
    results = []

    for b_start, b_end in zip(bins[:-1], bins[1:]):
        bin_frames = df_tracks[
            (df_tracks["timestamp_s"] >= b_start) &
            (df_tracks["timestamp_s"] <  b_end)
        ]

        # Count frames where at least one vehicle is in the zone
        in_zone = bin_frames[
            (bin_frames["cy"] >= y_min_px) &
            (bin_frames["cy"] <= y_max_px)
        ]

        occupied_frames = in_zone["frame_id"].nunique()
        total_frames_in_bin = int((b_end - b_start) * fps)

        occupancy_pct = (occupied_frames / max(total_frames_in_bin, 1)) * 100.0

        results.append({
            "bin_start":      round(b_start, 2),
            "bin_end":        round(b_end, 2),
            "occupied_frames": occupied_frames,
            "total_frames":   total_frames_in_bin,
            "occupancy_pct":  round(occupancy_pct, 2),
        })

    return pd.DataFrame(results)


def aggregate_parameters(video_name: str,
                          crossings: pd.DataFrame,
                          speed_df: pd.DataFrame,
                          occ_df: pd.DataFrame,
                          meta: Dict,
                          bin_s: float = BIN_SIZE_S) -> pd.DataFrame:
    
    total_dur_s = meta["duration_s"]
    seg_len_km  = SEGMENT_LENGTH_M.get(video_name, 38.0) / 1000.0
    bins        = np.arange(0, total_dur_s + bin_s, bin_s)
    
    PCU_WEIGHTS = {"motorbike": 0.3, "car": 1.0, "bus": 2.0, "truck": 2.5}

    records = []
    for b_start, b_end in zip(bins[:-1], bins[1:]):
        bin_dur_h = (b_end - b_start) / 3600.0

        n_motorbikes = n_cars = n_buses = n_trucks = 0
        n_crossings = 0

        # Volume: PCU Weighted and Actual Counts
        if not crossings.empty:
            mask_x = (crossings["cross_ts"] >= b_start) & (crossings["cross_ts"] < b_end)
            bin_cross = crossings[mask_x].copy()
            n_crossings = len(bin_cross)
            
            n_pcu = bin_cross['class_name'].map(PCU_WEIGHTS).fillna(1.0).sum()
            
            counts = bin_cross['class_name'].value_counts().to_dict()
            n_motorbikes = counts.get('motorbike', 0)
            n_cars       = counts.get('car', 0)
            n_buses      = counts.get('bus', 0)
            n_trucks     = counts.get('truck', 0)
        else:
            n_pcu = 0
            
        volume_veh_h = round(n_pcu / bin_dur_h, 1) if bin_dur_h > 0 else 0.0

        # Speed
        if not speed_df.empty:
            mask_s = ((speed_df["entry_ts"] < b_end) & (speed_df["exit_ts"]  > b_start))
            v_vals = speed_df.loc[mask_s, "speed_kmh"]
            avg_speed = round(v_vals.mean(), 2) if len(v_vals) > 0 else np.nan
            n_samples = len(v_vals)
        else:
            avg_speed, n_samples = np.nan, 0

        # Density: k = q / v
        density_veh_km = round(volume_veh_h / avg_speed, 2) if avg_speed and avg_speed > 0 else np.nan

        # Occupancy
        occupancy_pct = np.nan
        if not occ_df.empty:
            mask_o = ((occ_df["bin_start"] >= b_start) & (occ_df["bin_end"] <= b_end))
            occupancy_pct = round(occ_df.loc[mask_o, "occupancy_pct"].mean(), 2)

        records.append({
            "video_name":      video_name,
            "bin_start_s":     round(b_start, 1),
            "bin_end_s":       round(b_end, 1),
            "timestamp":       f"t={b_start:.0f}s-{b_end:.0f}s",
            "n_crossings":     n_crossings,
            "n_motorbikes":    n_motorbikes,
            "n_cars":          n_cars,
            "n_buses":         n_buses,
            "n_trucks":        n_trucks,
            "volume_veh_h":    volume_veh_h, 
            "speed_kmh":       avg_speed,
            "speed_samples":   n_samples,
            "density_veh_km":  density_veh_km,
            "occupancy_pct":   occupancy_pct,
            "segment_len_km":  seg_len_km,
        })
    return pd.DataFrame(records)


def process_video(video_name: str) -> Optional[pd.DataFrame]:
    """Full parameter pipeline for one video."""
    print(f"\n{'='*55}")
    print(f"  Computing parameters: {video_name}")

    tracks_path = os.path.join(TRACKS_DIR, f"tracks_{video_name}.csv")
    if not os.path.exists(tracks_path):
        print(f"  ❌ Track file not found: {tracks_path}")
        return None

    df_tracks = pd.read_csv(tracks_path)
    print(f"  Track rows loaded: {len(df_tracks)}")

    # Coordinate fix
    cols_to_fix = ['cx', 'cy', 'frame_id', 'timestamp_s']
    for col in cols_to_fix:
        if col in df_tracks.columns:
            df_tracks[col] = (df_tracks[col].astype(str)
                              .str.replace('[', '', regex=False)
                              .str.replace(']', '', regex=False))
            df_tracks[col] = pd.to_numeric(df_tracks[col], errors='coerce')
            
    df_tracks = df_tracks.dropna(subset=['cx', 'cy'])
    meta = load_video_meta(video_name)
    print(f"  Video meta: {meta['width']}x{meta['height']}, "
          f"{meta['fps']:.1f}fps, {meta['duration_s']:.1f}s")

    # Speed computation
    speed_df = compute_speed(df_tracks, meta, video_name)
    print(f"\n  Speed estimates: {len(speed_df)} tracks")
    if not speed_df.empty:
        print(f"    Mean speed    : {speed_df['speed_kmh'].mean():.1f} km/h")
        print(f"    Median speed  : {speed_df['speed_kmh'].median():.1f} km/h")

    # Volume and counts
    crossings = detect_line_crossings(df_tracks, meta, video_name)
    total_cross = len(crossings)
    print(f"\n  Line crossings: {total_cross}")
    
    if total_cross > 0:
        counts = crossings['class_name'].value_counts().to_dict()
        m_count = counts.get('motorbike', 0)
        c_count = counts.get('car', 0)
        b_count = counts.get('bus', 0)
        t_count = counts.get('truck', 0)

        print(f"    Total vehicles: {total_cross}")
        print(f"      * Motorbikes: {m_count} ({(m_count/total_cross)*100:.1f}%)")
        print(f"      * Cars:       {c_count} ({(c_count/total_cross)*100:.1f}%)")
        print(f"      * Buses:      {b_count} ({(b_count/total_cross)*100:.1f}%)")
        print(f"      * Trucks:     {t_count} ({(t_count/total_cross)*100:.1f}%)")
        
        # Calculate the overall PCU weighted rate for the console output
        PCU_WEIGHTS = {"motorbike": 0.3, "car": 1.0, "bus": 2.0, "truck": 2.5}
        pcu_total = sum(counts.get(k, 0) * v for k, v in PCU_WEIGHTS.items())
        cross_rate = pcu_total / (meta["duration_s"] / 3600)
        
        print(f"\n    Hourly rate:  {cross_rate:.1f} veh/h (PCU-weighted)")
        print(f"    By direction: {crossings['direction'].value_counts().to_dict()}")

    # Occupancy
    occ_df = compute_occupancy(df_tracks, meta, video_name, BIN_SIZE_S)
    if not occ_df.empty:
        print(f"\n  Occupancy (mean): {occ_df['occupancy_pct'].mean():.1f}%")

    # Aggregate into final parameter table
    params_df = aggregate_parameters(video_name, crossings, speed_df, occ_df, meta)

    print(f"\n  - Parameter summary")
    print(params_df[["timestamp", "volume_veh_h", "n_motorbikes", "n_cars", "speed_kmh"]].to_string(index=False))

    speed_path = os.path.join(OUTPUT_DIR, f"speed_{video_name}.csv")
    cross_path = os.path.join(OUTPUT_DIR, f"crossings_{video_name}.csv")
    speed_df.to_csv(speed_path, index=False)
    crossings.to_csv(cross_path, index=False)

    return params_df

def main():
    print("=" * 60)
    print("STEP 4 — Traffic Parameter Computation")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_params = []
    for name in VIDEOS:
        params = process_video(name)
        if params is not None and not params.empty:
            out_path = os.path.join(OUTPUT_DIR, f"params_{name}.csv")
            params.to_csv(out_path, index=False)
            print(f"\n  Saved → {out_path}")
            all_params.append(params)

    if all_params:
        combined = pd.concat(all_params, ignore_index=True)
        final_path = os.path.join(OUTPUT_DIR, "traffic_parameters_all.csv")
        combined.to_csv(final_path, index=False)
        print(f"\n  - Master results saved → {final_path}")

        # Print final summary
        print("\n" + "=" * 60)
        print("  FINAL SUMMARY — All Intersections")
        print("=" * 60)
        summary = (combined.groupby("video_name")
                   .agg(
                       avg_volume  =("volume_veh_h",   "mean"),
                       avg_speed   =("speed_kmh",       "mean"),
                       avg_density =("density_veh_km",  "mean"),
                       avg_occupancy=("occupancy_pct",  "mean"),
                   )
                   .round(2))
        print(summary.to_string())

    print("\n" + "=" * 60)
    print("- STEP 4 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
