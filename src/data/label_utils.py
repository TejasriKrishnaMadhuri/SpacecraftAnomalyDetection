import ast
import re

import numpy as np


VALID_CLASSES = {"point", "contextual"}


def parse_intervals(value):
    """Parse source anomaly intervals as zero-based, inclusive pairs."""
    intervals = ast.literal_eval(value)

    if not isinstance(intervals, list):
        raise ValueError("Anomaly intervals must be a list.")

    parsed = []

    for interval in intervals:
        if (
            not isinstance(interval, (list, tuple))
            or len(interval) != 2
            or not all(isinstance(x, int) for x in interval)
        ):
            raise ValueError(f"Invalid anomaly interval: {interval}")

        start, end = interval

        if start < 0 or end < start:
            raise ValueError(f"Invalid interval bounds: {interval}")

        parsed.append((start, end))

    return parsed


def parse_classes(value):
    """Parse source class strings such as [point, contextual]."""
    cleaned = value.strip()

    if not (cleaned.startswith("[") and cleaned.endswith("]")):
        raise ValueError(f"Invalid class format: {value}")

    contents = cleaned[1:-1].strip()

    if not contents:
        return []

    classes = [
        item.strip().strip("'\"")
        for item in contents.split(",")
    ]

    if any(item not in VALID_CLASSES for item in classes):
        raise ValueError(f"Unknown anomaly class: {value}")

    return classes


def build_channel_masks(records, num_values):
    """Build combined binary masks from all records for one channel."""
    anomaly = np.zeros(num_values, dtype=np.uint8)
    point = np.zeros(num_values, dtype=np.uint8)
    contextual = np.zeros(num_values, dtype=np.uint8)

    for intervals, classes in records:
        if len(intervals) != len(classes):
            raise ValueError(
                "Anomaly interval count does not match class count."
            )

        for (start, end), label in zip(intervals, classes):
            if end >= num_values:
                raise ValueError(
                    f"Interval {(start, end)} exceeds length {num_values}."
                )

            # Source intervals are inclusive, hence end + 1.
            target = slice(start, end + 1)

            anomaly[target] = 1

            if label == "point":
                point[target] = 1
            elif label == "contextual":
                contextual[target] = 1

    return {
        "is_anomaly": anomaly,
        "is_point_anomaly": point,
        "is_contextual_anomaly": contextual,
    }