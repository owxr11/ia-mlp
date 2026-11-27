"""
extract_features.py
Reads the mosaic built by build_mosaic.py, segments the hand in every image,
computes 6 shape features and writes data/processed/feature_table.csv

CSV format (required by the MLP script):
  - header in the first line
  - 6 feature columns + 'label' as the LAST column (0=paper, 1=rock, 2=scissors)
  - numeric only, NOT normalized, no id column

Run from the repository root:
    python src/extract_features.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MOSAIC_PATH = Path("data/mosaic/dataset_mosaic.png")
META_PATH = Path("data/mosaic/dataset_meta.json")
OUT_PATH = Path("data/processed/feature_table.csv")

HAND_THRESHOLD = 255   # a pixel darker than this is hand (background is 255)
MIN_HAND_PIXELS = 20   # images with fewer hand pixels are discarded
DARK_LEVEL = 25        # pixels below this gray level are "very dark"
DARK_FRACTION = 0.15   # flag image if more than 15% of hand pixels are very dark

FEATURES = ["area_ratio", "aspect_ratio", "extent",
            "solidity", "compactness", "finger_density"]


def segment(img: np.ndarray) -> np.ndarray:
    """Binary mask (1 = hand) of the largest blob, or None if there is no hand."""
    raw = (img < HAND_THRESHOLD).astype(np.uint8)
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None
    biggest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(raw)
    cv2.drawContours(mask, [biggest], -1, 1, thickness=-1)   # filled blob
    return mask, biggest


def compute_features(img: np.ndarray):
    """Return the 6 features of one image, or None if it cannot be measured."""
    mask, contour = segment(img)
    if mask is None or mask.sum() < MIN_HAND_PIXELS:
        return None

    hand_px = int(mask.sum())
    x, y, w, h = cv2.boundingRect(contour)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if area == 0 or perimeter == 0 or hull_area == 0:
        return None

    third = max(1, w // 3)                       # left third = finger side
    finger_zone = mask[y:y + h, x:x + third]

    return [
        hand_px / mask.size,                     # 1 area_ratio
        w / h,                                   # 2 aspect_ratio
        hand_px / (w * h),                       # 3 extent
        area / hull_area,                        # 4 solidity
        4 * np.pi * area / perimeter ** 2,       # 5 compactness
        float(finger_zone.mean()),               # 6 finger_density
    ]


def is_suspicious(img: np.ndarray) -> bool:
    """True if a large part of the hand is almost black (dataset artifacts)."""
    hand = img[img < HAND_THRESHOLD]
    return hand.size > 0 and (hand < DARK_LEVEL).mean() > DARK_FRACTION


def main() -> None:
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    mosaic = cv2.imread(str(MOSAIC_PATH), cv2.IMREAD_GRAYSCALE)
    if mosaic is None:
        raise FileNotFoundError(f"Could not read {MOSAIC_PATH}")

    cw, ch, cols = meta["cell_w"], meta["cell_h"], meta["cols"]
    rows, discarded, suspicious = [], [], []

    for cls in meta["classes"]:
        for k in range(cls["count"]):
            r, c = divmod(k, cols)
            y0 = (cls["start_row"] + r) * ch
            x0 = c * cw
            img = mosaic[y0:y0 + ch, x0:x0 + cw]

            feats = compute_features(img)
            name = f'{cls["name"]}/{cls["files"][k]}'
            if feats is None:
                discarded.append(name)
                continue
            if is_suspicious(img):
                suspicious.append(name)
            rows.append(feats + [cls["label"]])

    df = pd.DataFrame(rows, columns=FEATURES + ["label"])
    df["label"] = df["label"].astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, float_format="%.6f")

    # ---------------- summary ----------------
    names = {c["label"]: c["name"] for c in meta["classes"]}
    print(f"Saved {len(df)} rows -> {OUT_PATH}")
    print(f"Discarded images: {len(discarded)}", discarded[:10])
    print(f"Suspicious (very dark) images, kept in the table: {len(suspicious)}",
          suspicious[:10])

    print("\nRows per class:")
    print(df["label"].map(names).value_counts().to_string())

    print("\nMean of each feature per class:")
    print(df.groupby(df["label"].map(names))[FEATURES].mean().round(3).to_string())

    print("\nStd of each feature per class:")
    print(df.groupby(df["label"].map(names))[FEATURES].std().round(3).to_string())

    print("\nAny NaN/inf values:",
          bool(df.isna().any().any() or np.isinf(df[FEATURES].values).any()))


if __name__ == "__main__":
    main()