from pathlib import Path

path = Path(__file__).resolve().parents[2] / "docs/PHASE4_MODEL_EVALUATION.md"
text = path.read_text(encoding="utf-8")

required = [
    "Robust Z-Score",
    "Local Median",
    "Isolation Forest",
    "0.339502",
    "0.692386",
    "in-sample",
    "test labels",
    "Limitations",
    "Conclusion",
]

missing = [item for item in required if item not in text]

if missing:
    raise AssertionError(f"Missing documentation content: {missing}")

if len(text) < 4000:
    raise AssertionError("Documentation unexpectedly short.")

print("Documentation:", path)
print("Characters:", len(text))
print("Required sections and scientific caveats: verified")
print("PHASE 4 DOCUMENTATION VERIFICATION PASSED.")