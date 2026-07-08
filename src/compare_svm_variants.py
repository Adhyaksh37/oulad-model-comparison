"""
SVM Variants Comparison Runner
==============================
Orchestrates the execution of three SVM variant scripts and aggregates their results.

Purpose:
  This script runs separate SVM tuning variants in sequence, parses their accuracy metrics,
  aggregates results into a single DataFrame, and generates three comparison visualizations:
    1. Accuracy vs. Total Runtime (2-panel chart)
    2. SVM Cross-Validation Time Only (fair model-only timing comparison)
    3. Metrics Table (PNG image of all key stats)
  
  It also saves raw metrics to a CSV for further analysis.

Variants Tested:
  - Linear old: Baseline linear SVM (C in [0.5, 1.0, 2.0])
  - Improved RBF: Moderate RBF tuning (s1: 30 iterations, s2: 5x5 grid)
  - All Features RBF: Aggressive RBF tuning with all engineered features (s1: 50 iter, s2: 9x7 grid)

Outputs:
  - comparison_outputs/compare_variants_summary.csv: Raw metrics table
  - comparison_outputs/compare_accuracy_time.png: Accuracy & runtime comparison chart
  - comparison_outputs/compare_svm_cv_time.png: SVM CV time only chart
  - comparison_outputs/compare_metrics_table.png: Formatted metrics table
  - comparison_outputs/logs/*.log: Detailed execution logs for each variant
"""

import re
import sys
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


BASE_DIR = Path(__file__).resolve().parent          # src/ (where this script and the variant scripts live)
PROJECT_ROOT = BASE_DIR.parent                        # project root (one level up from src/)
OUTPUT_DIR = PROJECT_ROOT / "comparison_outputs"      # always write results here, regardless of cwd
LOG_DIR = OUTPUT_DIR / "logs"

VARIANTS = [
    ("Linear old", "comparing_svm_linear_old.py"),
    ("Improved RBF", "comparing_svm_improved.py"),
    ("All Features RBF", "comparing_svm_all_features.py"),
]
"""List of (label, script_name) tuples for all comparison variants."""


def safe_float(value, default=np.nan):
    """Convert a value to float, returning default if conversion fails."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_metrics(stdout_text):
    """
    Extract SVM accuracy and timing metrics from script stdout.
    
    Uses regex patterns to find:
      - SVM model name and accuracy % from 'Evaluating SVM...' section
      - SVM cross-validation time
      - Best model name and accuracy from final summary
    
    Args:
        stdout_text (str): Complete stdout output from a variant script
    
    Returns:
        dict: Keys are 'svm_model_name', 'svm_accuracy_pct', 'svm_cv_time_sec',
              'best_model', 'best_accuracy_pct' (NaN if not found)
    """
    svm_match = re.search(
        r"Evaluating\s+(SVM(?:\s*\(Linear\s+—\s+old\))?)\.\.\.[\s\S]*?Accuracy\s*:\s*([0-9.]+)%[\s\S]*?Time:\s*([0-9.]+)s",
        stdout_text,
        flags=re.IGNORECASE,
    )

    best_match = re.search(
        r"Best OULAD model:\s*(.+?)\s*\(([0-9.]+)%\s*accuracy\)",
        stdout_text,
        flags=re.IGNORECASE,
    )

    return {
        "svm_model_name": svm_match.group(1).strip() if svm_match else "SVM",
        "svm_accuracy_pct": safe_float(svm_match.group(2)) if svm_match else np.nan,
        "svm_cv_time_sec": safe_float(svm_match.group(3)) if svm_match else np.nan,
        "best_model": best_match.group(1).strip() if best_match else "N/A",
        "best_accuracy_pct": safe_float(best_match.group(2)) if best_match else np.nan,
    }


def run_variant(label, script_name):
    """
    Execute a single variant script and capture its output and timing.
    
    Args:
        label (str): Human-readable name for the variant
        script_name (str): Filename of the Python script to run
    
    Returns:
        dict: Metrics dict with script results, timing, and exit code
    """
    script_path = BASE_DIR / script_name
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = time.perf_counter() - t0

    metrics = parse_metrics(proc.stdout)
    metrics.update(
        {
            "variant": label,
            "script": script_name,
            "return_code": proc.returncode,
            "total_runtime_sec": elapsed,
            "stderr_len": len(proc.stderr or ""),
        }
    )

    # Save full stdout/stderr to log for debugging
    log_file = LOG_DIR / f"{script_path.stem}.log"
    log_file.write_text(proc.stdout + "\n\n--- STDERR ---\n" + (proc.stderr or ""), encoding="utf-8")

    return metrics


def build_plots(df):
    """
    Generate three PNG comparison charts from the results DataFrame.
    
    Charts:
      1. Accuracy vs. Total Runtime (2-panel): Left=SVM accuracy %, Right=Total runtime seconds
      2. SVM CV Time Only (single-panel): Fair model-to-model timing comparison
      3. Metrics Table (PNG): Formatted table of all key statistics
    
    Color scheme:
      - Accuracy bars: Blue, Green, Orange, Red (for up to 4 variants)
      - Runtime bars: Earth tones for differentiation
      - Value labels above each bar for easy reading
    
    Args:
        df (pd.DataFrame): Results from all variants with columns:
                          variant, svm_accuracy_pct, total_runtime_sec, svm_cv_time_sec
    """
    if plt is None:
        print("matplotlib is not installed. Skipping chart generation.")
        return

    labels = df["variant"].tolist()
    svm_accuracy = df["svm_accuracy_pct"].to_numpy(dtype=float)
    total_runtime = df["total_runtime_sec"].to_numpy(dtype=float)

    # === Panel 1: Accuracy & Runtime Comparison ===
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Accuracy subplot
    acc_colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759"]
    bars_acc = axes[0].bar(labels, svm_accuracy, color=acc_colors[:len(labels)])
    axes[0].set_title("SVM Accuracy Comparison")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 110)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(bars_acc, svm_accuracy):
        if np.isfinite(val):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}%", ha="center", va="bottom")

    # Runtime subplot
    time_colors = ["#9c755f", "#bab0ab", "#e15759", "#76b7b2"]
    bars_time = axes[1].bar(labels, total_runtime, color=time_colors[:len(labels)])
    axes[1].set_title("Total Script Runtime Comparison")
    axes[1].set_ylabel("Time (seconds)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(bars_time, total_runtime):
        if np.isfinite(val):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(total_runtime) * 0.01, f"{val:.1f}s", ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "compare_accuracy_time.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # === Panel 2: SVM CV Time Only (fair model-only timing) ===
    fig_svm_time, ax = plt.subplots(figsize=(8.5, 5.5))
    svm_time_colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759"]
    bars_svm_time = ax.bar(labels, df["svm_cv_time_sec"].to_numpy(dtype=float), color=svm_time_colors[:len(labels)])
    ax.set_title("SVM Cross-Validation Time Comparison")
    ax.set_ylabel("SVM CV Time (seconds)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    svm_time_vals = df["svm_cv_time_sec"].to_numpy(dtype=float)
    ymax = np.nanmax(svm_time_vals) if np.isfinite(svm_time_vals).any() else 0.0
    offset = max(0.1, ymax * 0.01)
    for bar, val in zip(bars_svm_time, svm_time_vals):
        if np.isfinite(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:.1f}s",
                ha="center",
                va="bottom",
            )

    fig_svm_time.tight_layout()
    fig_svm_time.savefig(OUTPUT_DIR / "compare_svm_cv_time.png", dpi=220, bbox_inches="tight")
    plt.close(fig_svm_time)

    # === Panel 3: Metrics Table as PNG ===
    table_df = df[[
        "variant",
        "svm_model_name",
        "svm_accuracy_pct",
        "svm_cv_time_sec",
        "total_runtime_sec",
        "return_code",
    ]].copy()
    table_df = table_df.rename(
        columns={
            "variant": "Variant",
            "svm_model_name": "SVM Type",
            "svm_accuracy_pct": "Accuracy (%)",
            "svm_cv_time_sec": "SVM CV Time (s)",
            "total_runtime_sec": "Total Runtime (s)",
            "return_code": "Exit Code",
        }
    )

    fig_table, ax = plt.subplots(figsize=(16, 3.8))
    ax.axis("off")
    render_df = table_df.copy()
    for col in ["Accuracy (%)", "SVM CV Time (s)", "Total Runtime (s)"]:
        render_df[col] = render_df[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")

    table = ax.table(
        cellText=render_df.values,
        colLabels=render_df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.6)
    fig_table.tight_layout()
    fig_table.savefig(OUTPUT_DIR / "compare_metrics_table.png", dpi=220, bbox_inches="tight")
    plt.close(fig_table)


def main():
    """
    Orchestrate the comparison workflow:
    1. Create output directories
    2. Run each variant script sequentially
    3. Parse results and aggregate metrics
    4. Sort by variant order
    5. Save CSV and generate visualizations
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for label, script in VARIANTS:
        print(f"Running: {script}")
        row = run_variant(label, script)
        all_rows.append(row)
        print(
            f"  Done ({row['total_runtime_sec']:.1f}s) | "
            f"SVM acc: {row['svm_accuracy_pct']:.2f}% | "
            f"Exit: {row['return_code']}"
        )

    # Aggregate and sort by variant order
    df = pd.DataFrame(all_rows)
    variant_order = [name for name, _ in VARIANTS]
    df["variant"] = pd.Categorical(df["variant"], categories=variant_order, ordered=True)
    df = df.sort_values("variant").reset_index(drop=True)

    # Save raw metrics
    summary_csv = OUTPUT_DIR / "compare_variants_summary.csv"
    df.to_csv(summary_csv, index=False)

    # Generate visualizations
    build_plots(df)

    print("\nOutputs generated:")
    print(f"- {summary_csv}")
    if plt is not None:
        print(f"- {OUTPUT_DIR / 'compare_accuracy_time.png'}")
        print(f"- {OUTPUT_DIR / 'compare_svm_cv_time.png'}")
        print(f"- {OUTPUT_DIR / 'compare_metrics_table.png'}")
    print(f"- {LOG_DIR} (run logs for each script)")


if __name__ == "__main__":
    main()
