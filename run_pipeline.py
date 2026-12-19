#!/usr/bin/env python3
"""
run_pipeline.py
---------------
Master pipeline runner for `ai-skill-mismatch-services`.

Usage:
    python run_pipeline.py          # Run Scripts 01-05 sequentially + Gate 5 check
    python run_pipeline.py --clean  # Wipe data/processed/ & outputs/ first
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

PIPELINE_SCRIPTS: List[Path] = [
    ROOT / "src" / "01_ingest_crosswalk.py",
    ROOT / "src" / "02_construct_mismatch_index.py",
    ROOT / "src" / "03_did_event_study.py",
    ROOT / "src" / "04_iv_and_rif_inequality.py",
    ROOT / "src" / "05_robustness_checks.py",
]

# Gate 5 required deliverable manifest:
# 3 .parquet panels, 2 .dta files, 3 .png figures, 4 .tex tables
GATE5_ARTIFACTS: List[Path] = [
    # 3 Parquet panels
    PROC_DIR / "services_panel.parquet",
    PROC_DIR / "plfs_worker_panel.parquet",
    PROC_DIR / "plfs_industry_quarter_panel.parquet",
    # 2 Stata .dta files
    PROC_DIR / "plfs_worker_panel.dta",
    PROC_DIR / "plfs_industry_quarter_panel.dta",
    # 3 Event-Study PNG figures
    FIG_DIR / "event_study_smi_edu.png",
    FIG_DIR / "event_study_ln_emp.png",
    FIG_DIR / "event_study_mean_ln_wage.png",
    # 4 LaTeX .tex tables
    TAB_DIR / "tab_did_revamp_check.tex",
    TAB_DIR / "tab_rif_quantiles.tex",
    TAB_DIR / "tab_robustness_placebo_winsor.tex",
    TAB_DIR / "tab_robustness_age_cohorts.tex",
]


def clean_outputs() -> None:
    """Wipe `data/processed/` and `outputs/` cleanly before a fresh pipeline run."""
    print("[run_pipeline] --clean enabled: wiping data/processed/ and outputs/...")
    for target in (PROC_DIR, FIG_DIR, TAB_DIR):
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)


def verify_gate5() -> None:
    """Enforce Gate 5: verify all 12 required outputs exist and are non-empty."""
    print("\n=== GATE 5: Deliverable Verification ===")
    missing: List[str] = []
    empty: List[str] = []

    for artifact in GATE5_ARTIFACTS:
        rel = str(artifact.relative_to(ROOT)).replace("\\", "/")
        if not artifact.exists():
            missing.append(rel)
            print(f"  [MISSING] {rel}")
        else:
            size = artifact.stat().st_size
            if size == 0:
                empty.append(rel)
                print(f"  [EMPTY  ] {rel}")
            else:
                print(f"  [OK     ] {rel} ({size:,} bytes)")

    if missing or empty:
        raise RuntimeError(
            f"GATE 5 FAILED: missing={missing}, empty={empty}"
        )
    print(f"[GATE 5] PASSED ({len(GATE5_ARTIFACTS)}/{len(GATE5_ARTIFACTS)} artifacts verified non-empty).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full AI skill mismatch econometrics pipeline.")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Wipe data/processed/ and outputs/ before executing Scripts 01-05.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.clean:
        clean_outputs()
    else:
        for d in (PROC_DIR, FIG_DIR, TAB_DIR):
            d.mkdir(parents=True, exist_ok=True)

    for script in PIPELINE_SCRIPTS:
        if not script.exists():
            print(f"[ERROR] Missing pipeline script: {script}", file=sys.stderr)
            return 1
        rel = str(script.relative_to(ROOT)).replace("\\", "/")
        print(f"\n{'=' * 72}\n[run_pipeline] Executing {rel}\n{'=' * 72}")
        t_step = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"[ERROR] {rel} exited with code {proc.returncode}. Halting pipeline.", file=sys.stderr)
            return proc.returncode
        print(f"[run_pipeline] Finished {rel} in {time.perf_counter() - t_step:.2f}s")

    verify_gate5()
    print(f"\n[run_pipeline] ALL 5 VERIFICATION GATES PASSED in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
