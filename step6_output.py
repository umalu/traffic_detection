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
import json
import sys
import glob
from datetime import datetime
from pathlib import Path

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

PARAMS_DIR   = "./output/parameters"
OUTPUT_DIR   = "./output"
FINAL_CSV    = f"./output/traffic_results_{timestamp}.csv"
SUMMARY_CSV  = f"./output/traffic_summary_{timestamp}.csv"
REPORT_TXT   = f"./output/analysis_report_{timestamp}.txt"
LOG_TXT      = f"./output/run_log_{timestamp}.txt"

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


def generate_final_csv(all_dfs: list) -> pd.DataFrame:
    if not all_dfs:
        print("  ❌ No data to export")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    combined["lane"] = "main" 
    combined["los"]  = combined.apply(compute_los, axis=1)

    # Added the new count columns to the final export schema
    final_cols = [
        "video_name", "timestamp", "bin_start_s", "bin_end_s",
        "lane",
        "volume_veh_h", "density_veh_km", "speed_kmh", "occupancy_pct",
        "los",
        "n_crossings", "n_motorbikes", "n_cars", "n_buses", "n_trucks", 
        "speed_samples", "segment_len_km",
    ]
    existing_cols = [c for c in final_cols if c in combined.columns]
    combined = combined[existing_cols]

    combined.to_csv(FINAL_CSV, index=False, float_format="%.2f")
    print(f"\n  - Final CSV -> {FINAL_CSV}  ({len(combined)} rows)")
    return combined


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

    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.2f")
    print(f"\n  - Summary CSV -> {SUMMARY_CSV}")
    return summary


def write_text_report(combined: pd.DataFrame, summary: pd.DataFrame):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "=" * 70,
        "TRAFFIC FLOW ANALYSIS REPORT",
        f"Generated: {now}",
        "=" * 70,
        "",
    ]

    if not summary.empty:
        lines += ["RESULTS BY INTERSECTION:", ""]
        for _, row in summary.iterrows():
            vname = row["video_name"]
            ctx   = VIDEO_CONTEXT.get(vname, vname)
            
            # Format the vehicle breakdown for the report
            tot = int(row['total_crossings'])
            m_pct = (row['total_motos'] / tot * 100) if tot > 0 else 0
            c_pct = (row['total_cars'] / tot * 100) if tot > 0 else 0
            b_pct = (row['total_buses'] / tot * 100) if tot > 0 else 0
            t_pct = (row['total_trucks'] / tot * 100) if tot > 0 else 0

            lines += [
                f"  [{vname.upper()}]",
                f"  {ctx}",
                f"  ---------------------------------------------",
                f"  Volume (Extrapolated) : {row['volume_mean']:.0f} veh/h (avg) | {row['volume_max']:.0f} peak",
                f"  Actual Video Count    : {tot} vehicles total",
                f"    * Motorbikes        : {int(row['total_motos'])} ({m_pct:.1f}%)",
                f"    * Cars              : {int(row['total_cars'])} ({c_pct:.1f}%)",
                f"    * Buses             : {int(row['total_buses'])} ({b_pct:.1f}%)",
                f"    * Trucks            : {int(row['total_trucks'])} ({t_pct:.1f}%)",
                f"  Speed                 : {row['speed_mean']:.1f} km/h (mean)",
                f"  Density               : {row['density_mean']:.1f} veh/km (avg)",
                f"  Level of Service      : LOS {row['dominant_los']}",
                "",
            ]

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "\n".join(lines))

def write_log(content):
    """Appends content to the timestamped log file."""
    with open(LOG_TXT, "a", encoding="utf-8") as f:
        f.write(content + "\n")
    print(content)

def main():
    print("=" * 60)
    print("STEP 6 — Output & Reporting")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_dfs = []
    # Process each video and save individual results with the new naming convention
    for name in VIDEOS:
        df = load_and_validate(name)
        if not df.empty:
            # Generate the specific filename: [videoname]_results_YYYYMMDD_HHMMSS.csv
            video_output_name = f"{name}_results_{timestamp}.csv"
            video_output_path = os.path.join(OUTPUT_DIR, video_output_name)
            summary_df = generate_summary(df)
            sum_name = f"{name}_summary_{timestamp}.csv"
            summary_df.to_csv(os.path.join(OUTPUT_DIR, sum_name), index=False)
            
            # Save the individual video result
            df.to_csv(video_output_path, index=False)
            print(f"  ✅ Saved video results → {video_output_name}")
            
            all_dfs.append(df)

    if not all_dfs:
        print("  ❌ No valid data found to report.")
        return

    # Generate aggregate reports
    combined = pd.concat(all_dfs, ignore_index=True)
    summary  = generate_summary(combined)
    write_text_report(combined, summary)

    print("\n  Master Report Files:")
    for f in [SUMMARY_CSV, REPORT_TXT]:
        if os.path.exists(f):
            print(f"  📄 {os.path.basename(f)}")

if __name__ == "__main__":
    main()
