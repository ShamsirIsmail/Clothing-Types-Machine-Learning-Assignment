# Clothing Types Classification

**An End-to-End Machine Learning Pipeline for Clothing Image Classification**

`Machine Learning` · `Computer Vision` · `Clustering` · `Explainable AI`

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

## Overview

This project classifies clothing images into five types for SAIA 2113 — Machine Learning at Universiti Teknologi Malaysia (UTM). It covers dataset collection and cleaning, preprocessing, supervised learning with MobileNetV2, explainability with Grad-CAM, and unsupervised clustering with K-Means.

| Information | Details |
|---|---|
| University | Universiti Teknologi Malaysia, Faculty of Artificial Intelligence |
| Course | SAIA 2113 — Machine Learning |
| Academic Session | Semester 1, 2026/2027 |
| Task | Multiclass image classification (5 classes) |
| Environment | Google Colab, Python |

## Dataset

- **Source:** [Clothing Dataset (Small)](https://github.com/alexeygrigorev/clothing-dataset-small) by Alexey Grigorev, licensed [CC0 1.0](documentation/DATASET_LICENSE.txt).
- **Final dataset:** 600 human-verified images, 120 per class.
- **Classes and labels:** t-shirt 0, pants 1, dress 2, shorts 3, outwear 4.
- **Split:** stratified 70/15/15 with seed 42, giving 420 train, 90 validation and 90 test images.
- **Preprocessing:** images are padded to a square with grey (128, 128, 128) and resized to 224 × 224 with LANCZOS. Pixels are scaled to [-1, 1] inside the model. Augmentation is applied to training images only.

The datasets, trained models and large result archives are kept in Google Drive and are not committed to this repository.

## Notebooks

The final submission uses three notebooks. Run them in order.

| # | Notebook | Contents | Open |
|---|---|---|---|
| 1 | [01_data_preparation.ipynb](notebooks/01_data_preparation.ipynb) | Dataset selection, cleaning results, EDA, label encoding, stratified split, resizing, normalization and augmentation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/01_data_preparation.ipynb) |
| 2 | [02_supervised_learning.ipynb](notebooks/02_supervised_learning.ipynb) | MobileNetV2 transfer learning, hyperparameter tuning, fine-tuning, test evaluation, error analysis and Grad-CAM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/02_supervised_learning.ipynb) |
| 3 | [03_unsupervised_learning.ipynb](notebooks/03_unsupervised_learning.ipynb) | Feature extraction, K-Means, optimal K, cluster evaluation, feature optimization and the supervised versus unsupervised comparison | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/03_unsupervised_learning.ipynb) |

The original phase notebooks (01 to 05) are kept unchanged in [notebooks/original/](notebooks/original/) as the record of how each result was first produced.

## How to run

1. Open a notebook in Colab with the badge above and mount Google Drive.
2. In Colab, `PROJECT_ROOT` is `/content/drive/MyDrive/SAIA2113_Clothing_Types_V2`; change it in the first code cell if your Drive folder is elsewhere. Outside Colab it comes from the `PROJECT_ROOT` environment variable. All other paths are relative to it.
3. Run all cells.

By default, each notebook **reuses the saved artifacts** (dataset splits, trained model weights and extracted features). It recomputes the results from them and asserts that they match the original runs. Optional flags run the full reproduction:

| Notebook | Flag | Effect |
|---|---|---|
| 1 | `VERIFY_ALL_IMAGES`, `REBUILD_FROM_SOURCE` | Re-hash every image, or rebuild the cleaned and processed images from the source dataset |
| 2 | `RUN_TRAINING` | Retrain the baseline, the tuning runs and the fine-tuned model |
| 3 | `RUN_FEATURE_EXTRACTION` | Re-extract ResNet50, HOG and DINOv2 features (needs `requirements_feature_extraction.txt`) |

All new outputs are written to `refactored/` inside `PROJECT_ROOT`. The original Drive files are never overwritten.

## Results

The notebooks compute all numbers from the saved model and features. The exact tables are written to `refactored/reports/`.

- **Supervised (MobileNetV2, fine-tuned):** 86 of 90 test images classified correctly.
- **Grad-CAM:** computed on layer `Conv_1` for one correctly classified image per class and the four misclassified test images.
- **Unsupervised (K-Means):** the Silhouette score selects K = 2 as optimal. K = 5, the number of clothing classes, is also reported for comparison with the labels. The feature representation is selected by a label-free stability rule.
- **Supplementary comparison:** K-Means is fitted on the 420 training images only. Clusters are mapped to classes using training labels, then evaluated on the same 90 test images as MobileNetV2. This mapping uses labels, so it is not a purely unsupervised result. The DINOv2 representation and its settings were chosen using all 600 images.

## Repository structure

```text
Clothing-Types-Machine-Learning-Assignment/
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_supervised_learning.ipynb
│   ├── 03_unsupervised_learning.ipynb
│   └── original/                   # original phase notebooks, unchanged
├── reports/                        # small configuration and summary files
├── assets/
├── documentation/
│   ├── AI_Prompt_Log.md
│   └── DATASET_LICENSE.txt
├── requirements.txt                # main environment (TensorFlow, scikit-learn)
├── requirements_feature_extraction.txt  # optional PyTorch feature extraction
├── requirements_original/          # requirements recorded during the original phases
└── README.md
```

## Reproducibility

- Fixed random seed 42 for selection, splitting, training and K-Means.
- SHA-256 hashes for the cleaned images, the processed pixels and the final model weights.
- Saved split manifests and a fixed feature row order (`image_index.csv`).
- Pinned library versions. `Pillow==11.3.0` is required to reproduce the resized images exactly.
- Every notebook asserts that its recomputed results match the saved originals.

## Academic integrity

AI tools (ChatGPT and Claude) assisted with code, debugging, documentation and dataset screening. They are documented in the [AI Prompt Log](documentation/AI_Prompt_Log.md). Dataset inclusion decisions were made by human review. The interpretation of Grad-CAM results and the discussion of the clustering results are written by the group.

## Acknowledgements

- Universiti Teknologi Malaysia — Faculty of Artificial Intelligence
- Alexey Grigorev — Clothing Dataset (Small)
- Open-source Python and machine learning communities

## Submission ZIP

`scripts/make_submission_zip.py` builds the source-code ZIP from this repository and the Drive project folder. The ZIP contains the notebooks, the 600-image dataset (one folder per class), the saved model and results, and the requirements. Its top folder is a complete project root, so the notebooks run from `notebooks/` with relative paths. See the script's docstring for the Colab command.
