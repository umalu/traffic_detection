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
from datetime import datetime
from pathlib import Path

PARAMS_DIR   = "./output/parameters"
OUTPUT_DIR   = "./output"
FINAL_CSV    = "./output/traffic_results_final.csv"
SUMMARY_CSV  = "./output/traffic_summary.csv"
REPORT_TXT   = "./output/analysis_report.txt"

VIDEOS       = ["hangkhay", "loduc", "nguyendu", "thaiha"]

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
        status  = "✅" if out_pct < 20 else "⚠️ "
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
    """Combine all videos, add LOS, normalise schema, export."""
    if not all_dfs:
        print("  ❌ No data to export")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Normalise schema
    combined["lane"]       = "main"   # single-lane analysis; extend for multi-lane
    combined["los"]        = combined.apply(compute_los, axis=1)

    # Final column order
    final_cols = [
        "video_name", "timestamp", "bin_start_s", "bin_end_s",
        "lane",
        "volume_veh_h", "density_veh_km", "speed_kmh", "occupancy_pct",
        "los",
        "n_crossings", "speed_samples", "segment_len_km",
    ]
    existing_cols = [c for c in final_cols if c in combined.columns]
    combined = combined[existing_cols]

    combined.to_csv(FINAL_CSV, index=False, float_format="%.2f")
    print(f"\n  ✅ Final CSV → {FINAL_CSV}  ({len(combined)} rows)")
    return combined


def generate_summary(combined: pd.DataFrame) -> pd.DataFrame:
    """Per-video aggregate summary table."""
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
               )
               .round(2)
               .reset_index())

    summary["dominant_los"] = summary.apply(
        lambda r: compute_los(pd.Series({
            "density_veh_km": r["density_mean"],
            "occupancy_pct":  r["occupancy_mean"]
        })), axis=1)

    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.2f")
    print(f"\n  ✅ Summary CSV → {SUMMARY_CSV}")
    return summary


def write_text_report(combined: pd.DataFrame, summary: pd.DataFrame):
    """Write a human-readable analysis report (Vietnamese + English)."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "=" * 70,
        "TRAFFIC FLOW ANALYSIS REPORT — HANOI INTERSECTIONS",
        "BÁO CÁO PHÂN TÍCH LƯU LƯỢNG GIAO THÔNG — HÀ NỘI",
        f"Generated: {now}",
        "=" * 70,
        "",
        "METHODOLOGY / PHƯƠNG PHÁP:",
        "  • Vehicle detection: YOLOv8 (classes: motorbike, car, bus, truck)",
        "  • Tracking: SORT (Kalman Filter + Hungarian algorithm IoU matching)",
        "  • Volume: virtual line crossing count → extrapolated to veh/h",
        "  • Speed: displacement × (1/px_per_m) ÷ elapsed_s × 3.6 [km/h]",
        "  • Density: k = q / v  (Greenshields fundamental relationship)",
        "  • Occupancy: fraction of frames with vehicle in detection zone",
        "  • LOS: HCM density thresholds adapted for Hanoi mixed traffic",
        "",
    ]

    if not summary.empty:
        lines += ["RESULTS BY INTERSECTION / KẾT QUẢ THEO NÚT GIAO:", ""]
        for _, row in summary.iterrows():
            vname = row["video_name"]
            ctx   = VIDEO_CONTEXT.get(vname, vname)
            lines += [
                f"  [{vname.upper()}]",
                f"  {ctx}",
                f"  ─────────────────────────────────────────────",
                f"  Volume (lưu lượng)    : {row['volume_mean']:.0f} veh/h (avg) | {row['volume_max']:.0f} peak",
                f"  Speed  (tốc độ)       : {row['speed_mean']:.1f} km/h (mean) | {row['speed_median']:.1f} median",
                f"  Density(mật độ)       : {row['density_mean']:.1f} veh/km (avg) | {row['density_max']:.1f} peak",
                f"  Occupancy (chiếm dụng): {row['occupancy_mean']:.1f}%",
                f"  Level of Service      : LOS {row['dominant_los']}",
                "",
            ]

    lines += [
        "EVALUATION CRITERIA / TIÊU CHÍ ĐÁNH GIÁ:",
        "  Volume  [veh/h]  Good: 200–2500  | <200 = low demand | >2500 = oversaturated",
        "  Speed   [km/h]   Good: 5–60      | <5 = near standstill | >60 = unusual",
        "  Density [veh/km] Good: 5–200     | >200 = jam conditions",
        "  Occupancy [%]    Good: 10–95%    | >95% = saturated detector zone",
        "",
        "  LOS A (<10 veh/km) : Free flow — minimal interaction",
        "  LOS B (10–20)      : Stable flow — some speed restriction",
        "  LOS C (20–35)      : Stable flow — significantly affected by other vehicles",
        "  LOS D (35–55)      : Approaching unstable — high density",
        "  LOS E (55–80)      : Unstable flow — operates at or near capacity",
        "  LOS F (>80)        : Forced/breakdown flow — stop-and-go",
        "",
        "NOTES / LƯU Ý:",
        "  • Clip durations are 16–27s; parameters are extrapolated to hourly rates.",
        "  • Speed estimates assume overhead perspective without full homography",
        "    correction; accuracy ±15–20% without ground-truth survey.",
        "  • Motorbike dominance (>70% of flow at all sites) means standard",
        "    passenger-car-unit (PCU) conversion should be applied for HCM analysis.",
        "  • Calibrate px_per_meter via output/calibration_ref_*.jpg for best accuracy.",
        "=" * 70,
    ]

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Also print to terminal
    print("\n" + "\n".join(lines))


def main():
    print("=" * 60)
    print("STEP 6 — Output & Reporting")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_dfs = []
    for name in VIDEOS:
        df = load_and_validate(name)
        if not df.empty:
            all_dfs.append(df)

    combined = generate_final_csv(all_dfs)
    summary  = generate_summary(combined)
    write_text_report(combined, summary)

    print("\n  Output files:")
    for f in [FINAL_CSV, SUMMARY_CSV, REPORT_TXT]:
        if os.path.exists(f):
            size = os.path.getsize(f)
            print(f"    ✅ {f}  ({size:,} bytes)")
        else:
            print(f"    ❌ {f}  (not generated)")

    print("\n" + "=" * 60)
    print("✅ STEP 6 COMPLETE — Pipeline finished")
    print("=" * 60)


if __name__ == "__main__":
    main()
