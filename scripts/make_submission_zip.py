"""Build the source-code ZIP for the SAIA 2113 submission.

The ZIP is laid out so that its top folder is a complete PROJECT_ROOT:
the notebooks in notebooks/ find every input through the relative path "..".

Usage (in Colab, after mounting Drive):
    !git clone -b main https://github.com/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment.git /content/repo
    !python /content/repo/scripts/make_submission_zip.py --repo /content/repo \
        --data /content/drive/MyDrive/SAIA2113_Clothing_Types_V2 --out /content/drive/MyDrive/SAIA2113_submission.zip
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

TOP = "SAIA2113_Clothing_Types"

# Code and documentation, taken from the Git repository
REPO_ITEMS = [
    "README.md",
    "requirements.txt",
    "requirements_feature_extraction.txt",
    "requirements_original",
    "documentation",
    "notebooks",
    "scripts/make_submission_zip.py",
]

# Dataset and saved artifacts, taken from the Drive project folder (read only)
DATA_ITEMS = [
    "cleaned_dataset",                                   # 600 curated images, one folder per class
    "processed_dataset",                                 # 224 x 224 images split into train/validation/test
    "reports/preprocessing",
    "reports/supervised",
    "reports/xai/20261205_041117_908304",                # original Grad-CAM maps (checked by Notebook 2)
    "models/supervised/selection/final_supervised_model.keras",
    "exports/unsupervised/Clothing_Types_Unsupervised_Results_20261213_142545_896659.zip",
]
DATA_FILES_IN_REPORTS = "*.csv"                          # Phase 1 cleaning records in reports/

SKIP_NAMES = {".ipynb_checkpoints", "__pycache__", ".DS_Store"}


def iter_files(path):
    if path.is_file():
        yield path
    else:
        for p in sorted(path.rglob("*")):
            if p.is_file() and not SKIP_NAMES.intersection(p.parts):
                yield p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    entries = []
    for item in REPO_ITEMS:
        src = args.repo / item
        assert src.exists(), f"Missing in repository: {item}"
        entries += [(p, p.relative_to(args.repo)) for p in iter_files(src)]
    for item in DATA_ITEMS:
        src = args.data / item
        assert src.exists(), f"Missing in Drive folder: {item}"
        entries += [(p, p.relative_to(args.data)) for p in iter_files(src)]
    entries += [(p, p.relative_to(args.data)) for p in sorted((args.data / "reports").glob(DATA_FILES_IN_REPORTS))]

    images = [e for e in entries if e[1].parts[0] == "cleaned_dataset" and e[1].suffix.lower() in {".jpg", ".jpeg", ".png"}]
    assert len(images) == 600, f"Expected 600 cleaned images, found {len(images)}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for src, rel in entries:
            archive.write(src, f"{TOP}/{rel.as_posix()}")

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"Wrote {args.out} | {len(entries)} files | {args.out.stat().st_size / 1e6:.1f} MB | sha256 {digest}")


if __name__ == "__main__":
    main()
