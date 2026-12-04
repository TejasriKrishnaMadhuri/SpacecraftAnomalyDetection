from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
AUDIT_FILE = ROOT / "data/interim/telemetry_audit.csv"

audit = pd.read_csv(AUDIT_FILE)

train_constant = audit[
    (audit["split"] == "train") &
    (audit["telemetry_constant"] == True)
]

print("Constant training channels recorded in audit:")
print(train_constant[["channel", "rows", "columns", "telemetry_min",
                      "telemetry_max", "telemetry_std"]].to_string(index=False))

print("\nIndependent verification against original arrays:")

verified = []

for _, row in train_constant.iterrows():
    channel = row["channel"]

    train = np.load(
        TRAIN_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    test = np.load(
        TEST_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    train_min = float(np.min(train[:, 0]))
    train_max = float(np.max(train[:, 0]))
    train_constant_actual = train_min == train_max

    test_min = float(np.min(test[:, 0]))
    test_max = float(np.max(test[:, 0]))
    test_constant_actual = test_min == test_max

    verified.append({
        "channel": channel,
        "train_constant": train_constant_actual,
        "train_value": train_min if train_constant_actual else None,
        "test_constant": test_constant_actual,
        "test_min": test_min,
        "test_max": test_max,
    })

    print(
        f"{channel}: train_constant={train_constant_actual}, "
        f"train_value={train_min if train_constant_actual else 'varies'}, "
        f"test_constant={test_constant_actual}, "
        f"test_range=[{test_min}, {test_max}]"
    )

verified_df = pd.DataFrame(verified)

assert len(verified_df) == 16
assert verified_df["train_constant"].all()
assert not verified_df["test_constant"].any()

print("\nVerified constant training channels:", len(verified_df))
print("All corresponding test channels are non-constant.")
print("\nCONSTANT CHANNEL INVESTIGATION PASSED.")