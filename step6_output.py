#!/usr/bin/env python3
"""
STEP 6 — Output, Logging & Final Report Generation
Xuất kết quả CSV và báo cáo tổng hợp

Output schema (per row):
  timestamp | video_name | lane | volume_veh_h | density_veh_km | speed_kmh | occupancy_pct
"""

import pandas as pd
import numpy as np
import os
import sys
import glob
from datetime import datetime
from pathlib import Path

# 1. Capture current timestamp for the run
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

PARAMS_DIR   = "./output/parameters"
OUTPUT_DIR   = "./output"

try:
    with open("./output/active_video.txt", "r") as f:
        VIDEOS = [f.read().strip()]
except FileNotFoundError:
    print("  ⚠️  active_video.txt not found. Please run Step 2 first.")
    VIDEOS = []

# Evaluation thresholds (Hanoi urban traffic context)
EVAL_CRITERIA = {
    "volume_veh_h":   {"good": (200, 2500), "unit": "veh/h"},
    "speed_kmh":      {"good": (5, 60),     "unit": "km/h"},
    "density_veh_km": {"good": (5, 200),    "unit": "veh/km"},
    "occupancy_pct":  {"good": (10, 95),    "unit": "%"},
}

VIDEO_CONTEXT = {
    "hangkhay":  "Hàng Khay — Pedestrian/tourist street, mixed traffic, daytime peak",
    "loduc":     "Lò Đúc    — Mid-width urban arterial, mixed motorbike/car",
    "nguyendu":  "Nguyễn Du  — Boulevard near schools, moderate density",
    "thaiha":    "Thái Hà   — Busy urban artery, heavy motorbike flow",
}


def load_and_validate(video_name: str) -> pd.DataFrame:
    """Load parameter CSV and flag any out-of-range values."""
    path = os.path.join(PARAMS_DIR, f"params_{video_name}.csv")
    if not os.path.exists(path):
        print(f"  ❌ Not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    print(f"\n  Loading {video_name}: {len(df)} time bins")

    for col, spec in EVAL_CRITERIA.items():
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if vals.empty:
            print(f"    ⚠️  {col}: no data")
            continue
        lo, hi = spec["good"]
        out_pct = ((vals < lo) | (vals > hi)).mean() * 100
        mean_v  = vals.mean()
        status  = "-" if out_pct < 20 else "⚠️ "
        print(f"    {status} {col:<18}: mean={mean_v:7.1f} {spec['unit']:8s} | "
              f"out-of-range={out_pct:.0f}%")

    return df


def compute_los(row: pd.Series) -> str:
    """
    Estimate Level of Service (LOS) A–F based on density (HCM method).
    Adapted for mixed Hanoi traffic conditions.
    """
    d = row.get("density_veh_km", np.nan)
    if pd.isna(d):
        # Fallback to occupancy
        o = row.get("occupancy_pct", np.nan)
        if pd.isna(o): return "N/A"
        d = o * 2  # rough proxy: 50% occupancy ≈ 100 veh/km

    if   d <  10: return "A"
    elif d <  20: return "B"
    elif d <  35: return "C"
    elif d <  55: return "D"
    elif d <  80: return "E"
    else:         return "F"


def generate_summary(combined: pd.DataFrame) -> pd.DataFrame:
    if combined.empty:
        return pd.DataFrame()

    summary = (combined.groupby("video_name")
               .agg(
                   bins           =("volume_veh_h",   "count"),
                   volume_mean    =("volume_veh_h",   "mean"),
                   volume_max     =("volume_veh_h",   "max"),
                   speed_mean     =("speed_kmh",       "mean"),
                   speed_median   =("speed_kmh",       lambda x: x.median()),
                   density_mean   =("density_veh_km",  "mean"),
                   density_max    =("density_veh_km",  "max"),
                   occupancy_mean =("occupancy_pct",   "mean"),
                   total_crossings=("n_crossings",     "sum"),
                   total_motos    =("n_motorbikes",    "sum"),
                   total_cars     =("n_cars",          "sum"),
                   total_buses    =("n_buses",         "sum"),
                   total_trucks   =("n_trucks",        "sum")
               )
               .round(2)
               .reset_index())

    summary["dominant_los"] = summary.apply(
        lambda r: compute_los(pd.Series({
            "density_veh_km": r["density_mean"],
            "occupancy_pct":  r["occupancy_mean"]
        })), axis=1)

    return summary


def write_video_text_report(df: pd.DataFrame, summary_row: pd.Series, video_name: str) -> str:
    """Generates a standalone text report for a specific video."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    report_filename = f"{video_name}_report_{timestamp}.txt"
    report_path = os.path.join(OUTPUT_DIR, report_filename)
    
    ctx = VIDEO_CONTEXT.get(video_name, video_name)
    
    tot = int(summary_row.get('total_crossings', 0))
    m_pct = (summary_row.get('total_motos', 0) / tot * 100) if tot > 0 else 0
    c_pct = (summary_row.get('total_cars', 0) / tot * 100) if tot > 0 else 0
    b_pct = (summary_row.get('total_buses', 0) / tot * 100) if tot > 0 else 0
    t_pct = (summary_row.get('total_trucks', 0) / tot * 100) if tot > 0 else 0

    lines = [
        "=" * 70,
        f"TRAFFIC FLOW ANALYSIS REPORT: {video_name.upper()}",
        f"Generated: {now}",
        "=" * 70,
        "",
        f"  Location Context: {ctx}",
        f"  ---------------------------------------------",
        f"  Volume (Extrapolated) : {summary_row.get('volume_mean', 0):.0f} veh/h (avg) | {summary_row.get('volume_max', 0):.0f} peak",
        f"  Actual Video Count    : {tot} vehicles total",
        f"    * Motorbikes        : {int(summary_row.get('total_motos', 0))} ({m_pct:.1f}%)",
        f"    * Cars              : {int(summary_row.get('total_cars', 0))} ({c_pct:.1f}%)",
        f"    * Buses             : {int(summary_row.get('total_buses', 0))} ({b_pct:.1f}%)",
        f"    * Trucks            : {int(summary_row.get('total_trucks', 0))} ({t_pct:.1f}%)",
        f"  Speed                 : {summary_row.get('speed_mean', 0):.1f} km/h (mean)",
        f"  Density               : {summary_row.get('density_mean', 0):.1f} veh/km (avg)",
        f"  Level of Service      : LOS {summary_row.get('dominant_los', 'N/A')}",
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        
    return report_path


def write_video_log(video_name: str, message: str):
    """Appends content to the timestamped log file specific to the video."""
    log_filename = f"{video_name}_log_{timestamp}.txt"
    log_path = os.path.join(OUTPUT_DIR, log_filename)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {message}\n")
    # Also print to console for real-time tracking
    print(f"  > {message}")


def main():
    print("=" * 60)
    print("STEP 6 — Output & Reporting")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for name in VIDEOS:
        print(f"\n✨ Processing Output for: {name.upper()}")
        write_video_log(name, f"Starting output generation for {name}")
        
        df = load_and_validate(name)
        
        if not df.empty:
            # Add Lane and LOS columns before exporting
            df["lane"] = "main" 
            df["los"]  = df.apply(compute_los, axis=1)

            # 1. Detailed Results CSV
            csv_name = f"{name}_results_{timestamp}.csv"
            csv_path = os.path.join(OUTPUT_DIR, csv_name)
            df.to_csv(csv_path, index=False)
            
            # 2. Summary CSV
            summary_df = generate_summary(df)
            sum_name = f"{name}_summary_{timestamp}.csv"
            sum_path = os.path.join(OUTPUT_DIR, sum_name)
            summary_df.to_csv(sum_path, index=False)
            
            # 3. Text Report
            report_path = write_video_text_report(df, summary_df.iloc[0], name)
            
            write_video_log(name, "Successfully exported Data, Summary, and Report.")
            
            # Visual Tree Output
            print(f"  ├─ 📄 Data:    {csv_name}")
            print(f"  ├─ 📊 Summary: {sum_name}")
            print(f"  ├─ 📝 Report:  {os.path.basename(report_path)}")
            print(f"  └─ 🗄️ Log:     {name}_log_{timestamp}.txt")
            
        else:
            write_video_log(name, "ERROR: No valid data found to report.")

    print("\n" + "=" * 60)
    print("- STEP 6 COMPLETE — Pipeline finished")
    print("=" * 60)


if __name__ == "__main__":
    main()