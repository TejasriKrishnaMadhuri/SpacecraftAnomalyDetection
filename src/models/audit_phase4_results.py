from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/interim"

FILES = [
    "baseline_robust_zscore_metrics.csv",
    "baseline_robust_zscore_corrected_metrics.csv",
    "baseline_local_median_metrics.csv",
    "baseline_isolation_forest_metrics.csv",
    "three_detector_comparison.csv",
    "three_detector_channel_winners.csv",
    "constant_channel_error_analysis.csv",
    "constant_channel_tolerance_sensitivity.csv",
]

inventory = []

print("========== PHASE 4 FINAL EVALUATION AUDIT ==========")

for filename in FILES:
    path = OUTPUT / filename

    if not path.exists():
        raise FileNotFoundError(f"Required evaluation artifact missing: {path}")

    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError(f"Evaluation artifact is empty: {filename}")

    inventory.append({
        "file": filename,
        "rows": len(frame),
        "columns": len(frame.columns),
        "column_names": ", ".join(frame.columns),
        "size_bytes": path.stat().st_size,
    })

    print(f"\n{filename}")
    print("Rows:", len(frame))
    print("Columns:", list(frame.columns))

    if "three_detector_comparison" in filename:
        print(frame.to_string(index=False))

    if "constant_channel_tolerance_sensitivity" in filename:
        print(frame.to_string(index=False))

result = pd.DataFrame(inventory)
destination = OUTPUT / "phase4_evaluation_artifact_inventory.csv"
result.to_csv(destination, index=False)

assert len(result) == len(FILES)
assert (result["rows"] > 0).all()

print("\n========== AUDIT SUMMARY ==========")
print("Artifacts verified:", len(result))
print("Empty artifacts:", int((result["rows"] == 0).sum()))
print("Saved:", destination)
print("\nPHASE 4 EVALUATION AUDIT PASSED.")