#!/usr/bin/env python3
"""
RUN_ALL.py — Master Pipeline Orchestrator
Chạy toàn bộ pipeline phân tích giao thông từ Step 1 → Step 6

Usage:
    python run_all.py                    # Run full pipeline
    python run_all.py --steps 1,2,3     # Run specific steps
    python run_all.py --skip 2,3        # Skip steps (use cached data)
    python run_all.py --demo            # Demo mode (fast, sampled frames)
"""

import sys
import os
import time
import argparse
import traceback
from pathlib import Path

# Ensure current directory is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STEPS = {
    1: ("Environment Setup",       "step1_setup",      "main"),
    2: ("Vehicle Detection",       "step2_detection",   "main"),
    3: ("Vehicle Tracking",        "step3_tracking",    "main"),
    4: ("Parameter Computation",   "step4_parameters",  "main"),
    5: ("Calibration",             "step5_calibration", "build_calibration"),
    6: ("Output & Report",         "step6_output",      "main"),
}

def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║   TRAFFIC FLOW ANALYSIS PIPELINE — HANOI 2026            ║
║   Phân tích lưu lượng giao thông Hà Nội                  ║
║   Videos: Hàng Khay | Lò Đúc | Nguyễn Du | Thái Hà       ║
╚══════════════════════════════════════════════════════════╝
""")

def run_step(step_num: int, demo_mode: bool = False) -> bool:
    """Run a single step and return success/failure."""
    name, module_name, func_name = STEPS[step_num]

    print(f"\n{'═'*60}")
    print(f"RUNNING STEP {step_num}: {name}")
    print(f"{'═'*60}")
    t0 = time.time()

    try:
        import importlib
        module = importlib.import_module(module_name)
        func   = getattr(module, func_name)

        # Inject demo mode flag if module supports it
        if demo_mode and step_num == 2:
            import step2_detection as s2
            original_stride = s2.STRIDE if hasattr(s2, 'STRIDE') else 1
            s2.STRIDE = 3   # process every 3rd frame in demo mode

        func()

        if demo_mode and step_num == 2:
            s2.STRIDE = original_stride

        elapsed = time.time() - t0
        print(f"\n✅ STEP {step_num} DONE ({elapsed:.1f}s)")
        return True

    except SystemExit:
        elapsed = time.time() - t0
        print(f"\n✅ STEP {step_num} DONE ({elapsed:.1f}s)")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n❌ STEP {step_num} FAILED ({elapsed:.1f}s): {e}")
        traceback.print_exc()
        return False


def main():
    print_banner()

    parser = argparse.ArgumentParser(description="Traffic Analysis Pipeline")
    parser.add_argument("--steps",  type=str, help="Comma-separated steps to run (e.g. 1,2,3)")
    parser.add_argument("--skip",   type=str, help="Comma-separated steps to skip")
    parser.add_argument("--demo",   action="store_true", help="Demo mode: faster, sampled frames")
    args = parser.parse_args()

    if args.steps:
        steps_to_run = [int(s) for s in args.steps.split(",")]
    else:
        steps_to_run = list(STEPS.keys())

    if args.skip:
        skip_set = set(int(s) for s in args.skip.split(","))
        steps_to_run = [s for s in steps_to_run if s not in skip_set]

    if args.demo:
        print("⚡ DEMO MODE — processing every 3rd frame for speed\n")

    print(f"Steps to run: {steps_to_run}")
    print(f"Demo mode: {args.demo}")

    overall_t0 = time.time()
    results = {}

    for step in steps_to_run:
        if step not in STEPS:
            print(f"⚠️  Unknown step: {step} — skipping")
            continue
        success = run_step(step, demo_mode=args.demo)
        results[step] = success
        if not success and step in [2, 3, 4]:
            # Critical steps — ask before continuing
            print(f"\n⚠️  Step {step} failed. Subsequent steps may have no data.")
            print("    Continuing anyway...")

    total_elapsed = time.time() - overall_t0

    print(f"\n{'═'*60}")
    print("PIPELINE SUMMARY")
    print(f"{'═'*60}")
    for step, ok in results.items():
        icon = "✅" if ok else "❌"
        name = STEPS[step][0]
        print(f"  {icon}  Step {step}: {name}")

    n_ok   = sum(results.values())
    n_total = len(results)
    print(f"\n  Result: {n_ok}/{n_total} steps succeeded")
    print(f"  Total time: {total_elapsed:.1f}s")

    if os.path.exists("output/traffic_results_final.csv"):
        import pandas as pd
        df = pd.read_csv("output/traffic_results_final.csv")
        print(f"\n  📊 Final dataset: {len(df)} rows × {len(df.columns)} columns")
        print(f"  📁 Output folder: output/")
        print(f"  📄 Main CSV: output/traffic_results_final.csv")
        print(f"  📝 Report:   output/analysis_report.txt")

    print(f"{'═'*60}")


if __name__ == "__main__":
    main()
