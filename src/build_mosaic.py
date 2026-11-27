"""
build_mosaic.py
Packs all the images in data/raw/{papel,piedra,tijera} into ONE grayscale
mosaic PNG, ordered by class, plus a JSON file with the layout.

Run from the repository root:
    python src/build_mosaic.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/mosaic")
CLASSES = ["papel", "piedra", "tijera"]   # labels 0, 1, 2
CELL_W, CELL_H = 30, 20                   # size of every image
COLS = 70                                 # images per mosaic row


def sorted_images(folder: Path) -> list[Path]:
    """PNG files in numeric order (0.png, 1.png, ..., 10.png) if possible."""
    files = list(folder.glob("*.png"))
    try:
        return sorted(files, key=lambda p: int(p.stem))
    except ValueError:                    # names are not plain numbers
        return sorted(files)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files_per_class = {c: sorted_images(RAW_DIR / c) for c in CLASSES}
    for c, files in files_per_class.items():
        if not files:
            raise FileNotFoundError(f"No PNG images found in {RAW_DIR / c}")

    # Every class starts on a new row of the mosaic
    rows_per_class = {c: -(-len(f) // COLS) for c, f in files_per_class.items()}
    total_rows = sum(rows_per_class.values())

    # White (255) background, same as the dataset's background
    mosaic = np.full((total_rows * CELL_H, COLS * CELL_W), 255, dtype=np.uint8)

    classes_meta = []
    start_row = 0
    for label, c in enumerate(CLASSES):
        files = files_per_class[c]
        for k, path in enumerate(files):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Could not read {path}")
            if img.shape != (CELL_H, CELL_W):
                raise ValueError(f"{path} has shape {img.shape}, "
                                    f"expected {(CELL_H, CELL_W)}")
            r, col = divmod(k, COLS)
            y = (start_row + r) * CELL_H
            x = col * CELL_W
            mosaic[y:y + CELL_H, x:x + CELL_W] = img

        classes_meta.append({
            "name": c,
            "label": label,
            "count": len(files),
            "start_row": start_row,
            "files": [p.name for p in files],
        })
        print(f"{c:7s} label={label}  images={len(files)}")
        start_row += rows_per_class[c]

    cv2.imwrite(str(OUT_DIR / "dataset_mosaic.png"), mosaic)

    meta = {"cell_w": CELL_W, "cell_h": CELL_H, "cols": COLS,
            "classes": classes_meta}
    with open(OUT_DIR / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMosaic saved: {mosaic.shape[1]}x{mosaic.shape[0]} px "
            f"-> {OUT_DIR / 'dataset_mosaic.png'}")


if __name__ == "__main__":
    main()