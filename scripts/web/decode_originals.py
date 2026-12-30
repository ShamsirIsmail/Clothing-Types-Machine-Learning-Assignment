"""Decode the 90 original test images with Pillow for the web parity test.

Applies the same steps as notebooks/02_data_preprocessing.ipynb before the
resize (EXIF transpose, convert to RGB) and writes each image as raw RGB
bytes, so that scripts/web/parity.js can run the JavaScript letterbox on
exactly the pixels the Python pipeline started from.

Usage:
    python scripts/web/decode_originals.py <cleaned_dataset_dir> <out_dir>
"""

import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]
PREDICTIONS = REPO / "results" / "tables" / "supervised" / "test_predictions.csv"


def main(cleaned_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    with open(PREDICTIONS, newline="") as f:
        for row in csv.DictReader(f):
            src = cleaned_dir / row["actual_class"] / row["filename"]
            with Image.open(src) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                name = Path(row["filename"]).stem + ".rgb"
                (out_dir / name).write_bytes(img.tobytes())
                index.append({"filename": row["filename"], "raw": name,
                              "width": img.width, "height": img.height})
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    print(f"decoded {len(index)} images to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
