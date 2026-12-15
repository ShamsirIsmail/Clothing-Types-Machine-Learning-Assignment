# Clothing Types Classification

**Supervised, unsupervised and explainable machine learning on clothing images**

`Machine Learning` · `Computer Vision` · `Clustering` · `Explainable AI`

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-16A34A?style=for-the-badge)

A five-class clothing image classifier (T-shirt, pants, dress, shorts, outerwear) built for SAIA 2113 Machine Learning at Universiti Teknologi Malaysia. A fine-tuned **MobileNetV2** reaches **95.56% test accuracy**, **K-Means** on DINOv2 features groups the same images into the five classes with **94.67% purity without labels**, and **Grad-CAM** shows which image regions drive each prediction.

| Information | Details |
| --- | --- |
| University | Universiti Teknologi Malaysia, Faculty of Artificial Intelligence |
| Course | SAIA 2113 Machine Learning, Semester 1, 2026/2027 |
| Team | Muhammad Haziq bin Muhamamd Azly (A25AI0111), Muhammad Shamsir bin Ismail (A25AI0119) |
| Environment | Google Colab (T4 GPU), Python, TensorFlow/Keras, scikit-learn |

<p align="center">
  <img src="results/figures/pipeline_architecture.png" alt="Pipeline architecture" width="720">
</p>

## Results

| Part | Method | Result |
| --- | --- | --- |
| Supervised | MobileNetV2 (ImageNet), tuned and fine-tuned | 86 / 90 test images correct · accuracy 95.56% · macro F1 95.58% |
| Unsupervised | DINOv2-small + PCA 100 + K-Means, K = 5 | ARI 0.874 · NMI 0.871 · purity 94.67% (all 600 images) |
| Unsupervised | Optimal K by Silhouette | K = 2: upper-body vs lower-body garments |
| Explainable AI | Grad-CAM on `Conv_1` + occlusion check | 5 correct + 4 misclassified test images, 13 maps |
| Comparison | Both methods on the same 90 test images | MobileNetV2 86 / 90 · K-Means mapped with training labels 88 / 90 |

<p align="center">
  <img src="results/figures/supervised/test_evaluation.png" alt="Test confusion matrix and per-class scores" width="820">
</p>

<p align="center">
  <img src="results/figures/xai/gradcam_correct.png" alt="Grad-CAM on correct predictions" width="820">
</p>

## Dataset

- **Source:** [Clothing Dataset (Small)](https://github.com/alexeygrigorev/clothing-dataset-small) by Alexey Grigorev, commit `11961516512414bf9f6c150a832cfd21b54a6b54`
- **Licence:** CC0 1.0 (see `documentation/DATASET_LICENSE.txt`)
- **Curation:** 2,278 images in the five classes → integrity and duplicate checks (SHA-256, pHash) → human label review (CLIP only flagged candidates) → 120 approved images per class = **600 images**
- **Split:** stratified 70 : 15 : 15 with seed 42 → 420 train / 90 validation / 90 test (18 test images per class)

| Class | Collected | Final |
| --- | ---: | ---: |
| T-shirt | 928 | 120 |
| Pants | 559 | 120 |
| Dress | 288 | 120 |
| Shorts | 257 | 120 |
| Outerwear (folder `outwear`) | 246 | 120 |
| **Total** | **2,278** | **600** |

## Repository structure

```
notebooks/
  01_data_preparation.ipynb      Part 1, Part 2b: curation, EDA, split, resizing, normalization, augmentation
  02_supervised_learning.ipynb   Part 2c-2d, Part 4: MobileNetV2 tuning, fine-tuning, test evaluation, Grad-CAM
  03_unsupervised_learning.ipynb Part 3, Part 5a: feature comparison, K-Means, cluster evaluation, comparison
results/
  figures/                       final figures used in the report
  tables/                        key result tables (CSV)
documentation/
  AI_Prompt_Log.md               AI assistance used during the project
  DATASET_LICENSE.txt            CC0 1.0 licence of the source dataset
requirements.txt
```

## How to run

The images, trained model and intermediate files are too large for GitHub and are kept in the project folder on Google Drive (`SAIA2113_Clothing_Types_V2`). The notebooks expect this layout:

```
SAIA2113_Clothing_Types_V2/
  cleaned_dataset/<class>/                 600 curated images
  processed_dataset/<split>/<class>/       224 x 224 PNG files
  reports/                                 manifests and saved results (CSV / JSON)
  models/supervised/selection/final_supervised_model.keras
  exports/unsupervised/Clothing_Types_Unsupervised_Results_20261213_142545_896659.zip
```

1. Copy the three notebooks into the project folder (Colab: `MyDrive/SAIA2113_Clothing_Types_V2`; locally: set `PROJECT_ROOT`).
2. `pip install -r requirements.txt` (Colab already has most of these).
3. Run the notebooks in order. By default each one loads the saved results and checks them against the original run, so no GPU is needed.
4. To repeat a stage from scratch, set `REBUILD_FROM_SOURCE`, `RUN_TRAINING` or `RUN_FEATURE_EXTRACTION` to `True` (GPU recommended). `REBUILD_FROM_SOURCE` downloads the source dataset and verifies every image against its SHA-256 hash.

All random seeds are fixed at 42. New figures and tables are written to `refactored/` inside the project folder.

## Acknowledgements

Dataset by Alexey Grigorev, with help from Kenes Shangereyev, Tagias.com and 32 volunteers. AI assistance is documented in `documentation/AI_Prompt_Log.md`.
