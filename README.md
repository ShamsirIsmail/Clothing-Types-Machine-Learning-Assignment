<div align="center">

# Clothing Types Classification

**Snap a photo of a clothing item and a fine-tuned MobileNetV2 tells you what it is.**<br>
Supervised, unsupervised and explainable machine learning on 600 curated clothing images.

<a href="https://shamsirismail.github.io/Clothing-Types-Machine-Learning-Assignment/"><img src="https://img.shields.io/badge/▶_Try_the_live_demo-2563EB?style=for-the-badge" alt="Try the live demo"></a>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-in_browser-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![Data CC0](https://img.shields.io/badge/data-CC0_1.0-16A34A?style=flat-square)

<a href="https://shamsirismail.github.io/Clothing-Types-Machine-Learning-Assignment/">
  <img src="results/figures/web/demo.gif" alt="The live demo: picking sample photos, reading the prediction and showing where the model looks" width="860">
</a>

[Live demo](#-live-demo) · [Results](#-results) · [How it works](#-how-it-works) · [Dataset](#-dataset) · [Run it yourself](#-run-it-yourself)

</div>

---

## ✦ At a glance

| | | | |
|:---:|:---:|:---:|:---:|
| **95.56%**<br><sub>test accuracy, MobileNetV2</sub> | **86 / 90**<br><sub>unseen test photos correct</sub> | **94.67%**<br><sub>K-Means purity, no labels used</sub> | **8.9 MB**<br><sub>model running in your browser</sub> |

A five-class clothing image classifier (**t-shirt, pants, dress, shorts, outerwear**) built for **SAIA 2113 Machine Learning** at Universiti Teknologi Malaysia.

| | |
| --- | --- |
| University | Universiti Teknologi Malaysia, Faculty of Artificial Intelligence |
| Course | SAIA 2113 Machine Learning, Semester 1, 2026/2027 |
| Team | Muhammad Haziq bin Muhamamd Azly (A25AI0111), Muhammad Shamsir bin Ismail (A25AI0119) |
| Environment | Google Colab (T4 GPU), Python, TensorFlow/Keras, scikit-learn |

## ▶ Live demo

**[shamsirismail.github.io/Clothing-Types-Machine-Learning-Assignment](https://shamsirismail.github.io/Clothing-Types-Machine-Learning-Assignment/)**

The trained model runs fully in the browser with TensorFlow.js. Photos are never uploaded.

| Feature | What you can do |
| --- | --- |
| 📷 **Upload, paste or camera** | Drop in any photo of one clothing item, or point your phone camera at it |
| 🔴 **Live mode** | Keep the camera open and watch the prediction update about three times a second |
| 🔍 **Where is it looking?** | Grey out 49 patches one by one to see which parts of the photo drive the answer |
| 🎚️ **Confidence explorer** | Drag a threshold over the 90 real test predictions and see the accuracy / coverage trade-off |
| 🧮 **Confusion matrix** | Hover any cell to read which classes get mixed up |

<details>
<summary><b>How do we know the browser gives the same answers as the notebook?</b></summary>
<br>

The Keras model was exported without its augmentation layers (all 262 weights copied unchanged) and converted to a TensorFlow.js graph model. The letterbox resize was ported from Pillow's Lanczos code to JavaScript ([`docs/js/preprocess.js`](docs/js/preprocess.js)).

| Check on the 90 test images | Correct | Same class as notebook | Max probability difference |
| --- | :---: | :---: | :---: |
| Processed PNGs → browser model | 86 / 90 | 90 / 90 | 0.0000038 |
| Original JPEGs → JS resize → browser model | 86 / 90 | 90 / 90 | 0.0000038 |

The JavaScript resize is pixel-identical to the notebook's output for all 90 images. Scripts and re-run commands: [`scripts/web/`](scripts/web/README.md).

</details>

## ◆ Results

| Part | Method | Result |
| --- | --- | --- |
| Supervised | MobileNetV2 (ImageNet), tuned and fine-tuned | 86 / 90 test images correct · accuracy 95.56% · macro F1 95.58% |
| Unsupervised | DINOv2-small + PCA 100 + K-Means, K = 5 | ARI 0.874 · NMI 0.871 · purity 94.67% (all 600 images) |
| Unsupervised | Optimal K by Silhouette | K = 2: upper-body vs lower-body garments |
| Explainable AI | Grad-CAM on `Conv_1` + occlusion check | 5 correct + 4 misclassified test images, 13 maps |
| Comparison | Both methods on the same 90 test images | MobileNetV2 86 / 90 · K-Means mapped with training labels 88 / 90 |

> **Note on the comparison:** K-Means only becomes a classifier after its clusters are mapped to classes using the training labels, so the 88 / 90 is not a label-free result.

<details open>
<summary><b>Supervised: test confusion matrix and per-class scores</b></summary>
<br>
<p align="center"><img src="results/figures/supervised/test_evaluation.png" alt="Test confusion matrix and per-class scores" width="820"></p>
</details>

<details>
<summary><b>Supervised: tuning and fine-tuning curves</b></summary>
<br>
<p align="center"><img src="results/figures/supervised/hyperparameter_heatmaps.png" alt="Hyperparameter heatmaps" width="820"></p>
<p align="center"><img src="results/figures/supervised/fine_tuning_learning_curves.png" alt="Fine-tuning learning curves" width="820"></p>
</details>

<details>
<summary><b>Supervised: the 4 misclassified test images</b></summary>
<br>
<p align="center"><img src="results/figures/supervised/misclassified_images.png" alt="Misclassified test images" width="760"></p>
</details>

<details>
<summary><b>Explainable AI: Grad-CAM on correct and incorrect predictions</b></summary>
<br>
<p align="center"><img src="results/figures/xai/gradcam_correct.png" alt="Grad-CAM on correct predictions" width="820"></p>
<p align="center"><img src="results/figures/xai/gradcam_incorrect.png" alt="Grad-CAM on incorrect predictions" width="820"></p>
</details>

<details>
<summary><b>Unsupervised: feature comparison, cluster quality and contingency</b></summary>
<br>
<p align="center"><img src="results/figures/unsupervised/representation_comparison.png" alt="Representation comparison" width="820"></p>
<p align="center"><img src="results/figures/unsupervised/selected_elbow_silhouette.png" alt="Elbow and silhouette" width="820"></p>
<p align="center"><img src="results/figures/unsupervised/selected_pca_projection.png" alt="PCA projection" width="700"></p>
<p align="center"><img src="results/figures/unsupervised/selected_contingency_k5.png" alt="Contingency table K=5" width="600"></p>
<p align="center"><img src="results/figures/unsupervised/selected_cluster_samples_k5.png" alt="Cluster samples K=5" width="820"></p>
</details>

<details>
<summary><b>Supervised vs unsupervised on the same 90 test images</b></summary>
<br>
<p align="center"><img src="results/figures/unsupervised/supervised_vs_unsupervised.png" alt="Supervised vs unsupervised" width="820"></p>
</details>

## ⚙ How it works

```mermaid
flowchart LR
    A["Clothing Dataset (Small)<br/>2,278 images, 5 classes"] --> B["Curation<br/>SHA-256 · pHash · human review"]
    B --> C["600 images<br/>120 per class"]
    C --> D["Split 70 / 15 / 15<br/>letterbox 224 × 224"]
    D --> E["MobileNetV2<br/>tuning + fine-tuning"]
    D --> F["DINOv2 features<br/>PCA + K-Means"]
    E --> G["Test evaluation<br/>86 / 90"]
    E --> H["Grad-CAM<br/>+ occlusion"]
    F --> I["Cluster evaluation<br/>ARI · NMI · purity"]
    G --> J["Comparison"]
    I --> J
    E --> K["TensorFlow.js export<br/>live demo"]

    classDef data fill:#eef4ff,stroke:#2563eb,color:#1e3a8a;
    classDef model fill:#f5f3ff,stroke:#8b5cf6,color:#4c1d95;
    classDef out fill:#f0fdf4,stroke:#16a34a,color:#14532d;
    class A,B,C,D data;
    class E,F model;
    class G,H,I,J,K out;
```

<p align="center">
  <img src="results/figures/pipeline_architecture.png" alt="Pipeline architecture" width="720">
</p>

## ◇ Dataset

- **Source:** [Clothing Dataset (Small)](https://github.com/alexeygrigorev/clothing-dataset-small) by Alexey Grigorev, commit `11961516512414bf9f6c150a832cfd21b54a6b54`
- **Licence:** CC0 1.0 (see [`documentation/DATASET_LICENSE.txt`](documentation/DATASET_LICENSE.txt))
- **Split:** stratified 70 : 15 : 15 with seed 42 → 420 train / 90 validation / 90 test (18 test images per class)

| Class | Collected | Final |
| --- | ---: | ---: |
| T-shirt | 928 | 120 |
| Pants | 559 | 120 |
| Dress | 288 | 120 |
| Shorts | 257 | 120 |
| Outerwear (folder `outwear`) | 246 | 120 |
| **Total** | **2,278** | **600** |

<details>
<summary><b>How the 600 images were chosen</b></summary>
<br>

1. Integrity and resolution checks on all 2,278 images in the five classes.
2. Exact duplicates by SHA-256 and near-duplicates by perceptual hash, then manual review.
3. Human label review with written class criteria. CLIP was only used to flag candidates, never to assign labels.
4. 120 approved images per class, saved with a manifest of SHA-256 hashes.

</details>

## ▸ Repository structure

```
notebooks/
  01_data_preparation.ipynb      Part 1, Part 2b: curation, EDA, split, resizing, normalization, augmentation
  02_supervised_learning.ipynb   Part 2c-2d, Part 4: MobileNetV2 tuning, fine-tuning, test evaluation, Grad-CAM
  03_unsupervised_learning.ipynb Part 3, Part 5a: feature comparison, K-Means, cluster evaluation, comparison
results/
  figures/                       final figures used in the report (plus the demo GIF)
  tables/                        key result tables (CSV), test predictions, web parity results
docs/                            the live demo website (GitHub Pages): HTML, CSS, JS and the TF.js model
scripts/web/                     export to TensorFlow.js and the browser parity test
documentation/
  AI_Prompt_Log.md               AI assistance used during the project
  DATASET_LICENSE.txt            CC0 1.0 licence of the source dataset
requirements.txt
```

## ▷ Run it yourself

<details>
<summary><b>Notebooks (Google Colab)</b></summary>
<br>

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

</details>

<details>
<summary><b>The website, locally</b></summary>
<br>

```bash
cd docs
python -m http.server 8000
# open http://localhost:8000
```

The camera needs `localhost` or HTTPS. To rebuild `docs/model/` from the Keras file, follow [`scripts/web/README.md`](scripts/web/README.md).

</details>

## ♡ Acknowledgements

Dataset by Alexey Grigorev, with help from Kenes Shangereyev, Tagias.com and 32 volunteers. AI assistance is documented in [`documentation/AI_Prompt_Log.md`](documentation/AI_Prompt_Log.md).

<div align="center"><sub>Universiti Teknologi Malaysia · SAIA 2113 Machine Learning · 2026/2027</sub></div>
