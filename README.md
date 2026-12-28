# Clothing Types Classification

**An End-to-End Machine Learning Pipeline for Clothing Image Classification**

`Machine Learning` · `Computer Vision` · `Clustering` · `Explainable AI`

---

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-2563EB?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-In_Development-16A34A?style=for-the-badge)


## Live Demo

Try the trained model in your browser: **[shamsirismail.github.io/Clothing-Types-Machine-Learning-Assignment](https://shamsirismail.github.io/Clothing-Types-Machine-Learning-Assignment/)**

Upload or take a photo of one clothing item and the fine-tuned MobileNetV2 predicts t-shirt, pants, dress, shorts or outerwear, with a confidence for each class. It runs fully in the browser with TensorFlow.js, so photos are never uploaded. The site lives in [`docs/`](docs/); how the browser model was exported and checked against the notebook is in [`scripts/web/`](scripts/web/README.md).

## Overview

Clothing Types Classification is a machine learning project developed for SAIA 2113 — Machine Learning at Universiti Teknologi Malaysia (UTM).

The project explores the classification of clothing images through a structured pipeline involving dataset collection, quality assessment, supervised learning, unsupervised clustering, and model explainability.

The project prioritizes data quality, reproducibility, reliable evaluation, and meaningful interpretation of machine learning predictions.

## Project Information

| Information | Details |
|---|---|
| University | Universiti Teknologi Malaysia |
| Faculty | Faculty of Artificial Intelligence |
| Course | SAIA 2113 — Machine Learning |
| Academic Session | Semester 1, 2026/2027 |
| Project Type | Multiclass Image Classification |
| Development Environment | Google Colab |
| Programming Language | Python |
| Project Status | In Development |

## Project Objectives

- Develop a curated and balanced clothing image dataset.
- Implement a reproducible image preprocessing pipeline.
- Develop and evaluate a supervised classification model.
- Explore clothing image similarities using K-Means clustering.
- Interpret model predictions using Explainable AI.
- Compare supervised and unsupervised learning approaches.

## Dataset

The project uses the Clothing Dataset (Small) by Alexey Grigorev as its primary data source.

- **Source:** [Clothing Dataset — GitHub](https://github.com/alexeygrigorev/clothing-dataset-small)
- **Dataset licence:** CC0-1.0
- **Original source:** 3,781 images across 10 categories
- **Selected raw images:** 2,278 images
- **Final curated dataset:** 600 images
- **Selected classes:** 5

### Class Distribution

| Clothing Class | Raw Images | Final Images |
|---|---:|---:|
| T-Shirt | 928 | 120 |
| Pants | 559 | 120 |
| Dress | 288 | 120 |
| Shorts | 257 | 120 |
| Outerwear | 246 | 120 |
| **Total** | **2,278** | **600** |

The final dataset contains an equal number of images per class. The original folder label `outwear` is retained for implementation consistency.


<h3>Dataset Preview</h3>

<p align="center">
  <img src="assets/final_dataset_samples.png"
       alt="Curated Clothing Types Dataset"
       width="900">
</p>

<p align="center">
  <sub>600 curated images · 5 clothing categories · 120 images per class</sub>
</p>



### Dataset Quality Assurance

The dataset was curated through a combination of automated technical checks and human visual verification.

The cleaning workflow includes:

- Image integrity and readability verification
- Image resolution assessment
- Exact duplicate detection using SHA-256
- Potential near-duplicate detection using perceptual hashing
- Manual duplicate verification
- Clothing class criteria definition
- Interactive visual label verification
- CLIP-assisted candidate screening
- Human-approved final image selection
- Dataset manifest and file integrity validation

CLIP was used to assist candidate screening rather than automatically assign ground-truth labels.

### Cleaning Outcomes

| Assessment | Result |
|---|---:|
| Raw images assessed | 2,278 |
| Unreadable images detected | 0 |
| Low-resolution images detected | 0 |
| Exact duplicate pairs detected | 0 |
| Potential near-duplicate pairs | 4 |
| Confirmed duplicates among reviewed pairs | 0 |
| Human-approved images | 602 |
| Final selected images | 600 |
| Final validation checks passed | 8/8 |

Pending, rejected, and uncertain images are excluded from the final dataset.


## Machine Learning Pipeline

The project follows a structured machine learning workflow, integrating data quality assurance, supervised classification, unsupervised clustering, and model explainability.

```mermaid
flowchart TD
    A["01 - Data Collection & Cleaning"]
    B["02 - Data Preprocessing"]
    C["03 - Supervised Learning"]
    D["04 - Unsupervised Learning"]
    E["05 - Explainable AI"]
    F["06 - Comparative Analysis"]

    A --> B
    B --> C
    B --> D
    C --> E
    E --> F
    D --> F

    classDef completed fill:#dcfce7,stroke:#16a34a,color:#166534,stroke-width:2px;
    classDef next fill:#dbeafe,stroke:#2563eb,color:#1e40af,stroke-width:2px;
    classDef planned fill:#f1f5f9,stroke:#94a3b8,color:#334155;

    class A completed;
    class B next;
    class C,D,E,F planned;
```

**Status:** Completed (Green) · Next Phase (Blue) · Planned (Grey)

### Implementation Details

<details>
<summary><b>01 — Data Collection & Cleaning</b> · Completed</summary>

<br>

**Objective**

Build a balanced and carefully curated clothing image dataset with consistent class labels.

**Implementation**

- Dataset acquisition and class selection
- Image integrity and resolution assessment
- SHA-256 exact duplicate detection
- Perceptual hash similarity analysis
- Interactive human label verification
- CLIP-assisted candidate screening
- Final dataset validation and export

**Results**

| Metric | Result |
|---|---:|
| Raw images | 2,278 |
| Final images | 600 |
| Clothing categories | 5 |
| Images per class | 120 |
| Validation checks | 8/8 passed |

**Technologies:** Pandas, Pillow, ImageHash, PyTorch, Transformers, ipywidgets.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/01_data_collection.ipynb)

</details>

<details>
<summary><b>02 — Data Preprocessing</b> · Next Phase</summary>

<br>

**Objective**

Prepare the cleaned dataset for reliable machine learning experiments.

**Planned Implementation**

- Image resizing and aspect ratio preservation
- RGB image conversion
- Pixel normalization
- Numerical label encoding
- Stratified train, validation, and test splitting
- Training-only data augmentation
- Data leakage prevention

**Expected Outputs**

- Reproducible dataset splits
- Class mapping
- Preprocessing configuration
- Dataset distribution visualizations

**Technologies:** NumPy, Pillow, TensorFlow, scikit-learn.

</details>

<details>
<summary><b>03 — Supervised Learning</b> · Planned</summary>

<br>

**Objective**

Develop and evaluate a multiclass clothing classification model.

**Planned Implementation**

- MobileNetV2 transfer learning
- Classification head development
- Hyperparameter tuning
- Model training and validation
- Independent test set evaluation

**Evaluation Metrics**

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Confusion Matrix

**Expected Outputs**

Trained classification model, learning curves, classification report, and confusion matrix.

</details>

<details>
<summary><b>04 — Unsupervised Learning</b> · Planned</summary>

<br>

**Objective**

Investigate whether clothing images can be grouped into meaningful clusters without using class labels during clustering.

**Planned Implementation**

- Independent image feature extraction
- Feature scaling
- Dimensionality reduction using PCA
- K-Means clustering
- Optimal cluster selection
- Cluster interpretation

**Evaluation Metrics**

- Elbow Method
- Silhouette Score
- Adjusted Rand Index
- Normalized Mutual Information

**Expected Outputs**

Cluster visualizations, clustering evaluation, and representative cluster samples.

</details>

<details>
<summary><b>05 — Explainable AI</b> · Planned</summary>

<br>

**Objective**

Interpret the visual features influencing supervised model predictions.

**Planned Implementation**

- Grad-CAM heatmap generation
- Visualization of important image regions
- Correct classification analysis
- Misclassification analysis
- Identification of potential model biases

**Expected Outputs**

Grad-CAM visualizations and documented prediction interpretations.

</details>

<details>
<summary><b>06 — Comparative Analysis</b> · Planned</summary>

<br>

**Objective**

Compare the strengths, limitations, and performance of supervised and unsupervised learning approaches.

**Planned Implementation**

- Comparison of evaluation results
- Analysis of classification and clustering behavior
- Investigation of ambiguous clothing categories
- Discussion of dataset and model limitations
- Recommendations for future improvements

**Expected Outputs**

Comparative results and documented experimental findings.

</details>


## Implementation Notebooks

| Phase | Notebook | Status |
|---|---|---|
| 01 | Data Collection and Cleaning | Completed |
| 02 | Data Preprocessing | Planned |
| 03 | Supervised Learning | Planned |
| 04 | Unsupervised Learning | Planned |
| 05 | Explainable AI | Planned |
| 06 | Comparative Analysis | Planned |

### Phase 01 — Data Collection and Cleaning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/01_data_collection.ipynb)


## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Colab | Development and experimentation |
| Google Drive | Dataset and experiment storage |
| GitHub | Version control and collaboration |
| NumPy | Numerical operations |
| Pandas | Dataset management and analysis |
| Pillow | Image processing |
| ImageHash | Perceptual duplicate detection |
| Matplotlib | Data visualization |
| ipywidgets | Interactive dataset verification |
| PyTorch | CLIP inference |
| Hugging Face Transformers | Pretrained CLIP model |
| TensorFlow / Keras | Planned supervised learning implementation |
| scikit-learn | Planned preprocessing, clustering and evaluation |

## Planned Evaluation Metrics

### Supervised Learning

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Confusion Matrix
- Training and Validation Curves

### Unsupervised Learning

- Elbow Method
- Silhouette Score
- Adjusted Rand Index
- Normalized Mutual Information
- Cluster Contingency Table

### Explainable AI

- Grad-CAM Heatmaps
- Correct Classification Analysis
- Misclassification Analysis
- Visual Feature Interpretation

## Project Structure

The following structure will be developed throughout the project.

```text
Clothing-Types-Machine-Learning-Assignment/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_supervised_learning.ipynb
│   ├── 04_unsupervised_learning.ipynb
│   ├── 05_explainable_ai.ipynb
│   └── 06_comparative_analysis.ipynb
├── scripts/
├── reports/
├── assets/
├── documentation/
├── requirements.txt
├── .gitignore
└── README.md
```

Raw datasets and large experiment artifacts are maintained separately from the source code repository.


<details>
<summary><b>02 — Data Preprocessing</b> · Completed</summary>

<br>

### Overview

The cleaned dataset was standardized and validated
to ensure consistent and reproducible input for
machine learning experiments.

### Preprocessing Pipeline

- Exploratory Data Analysis (EDA)
- Numerical label encoding
- Stratified dataset splitting
- Aspect-ratio-preserving image resizing
- RGB standardization
- MobileNetV2-compatible pixel normalization
- Training-only online data augmentation
- Final dataset integrity validation


## Supervised Learning — MobileNetV2

The supervised classification pipeline uses MobileNetV2
with ImageNet pretrained weights, hyperparameter tuning,
and partial backbone fine-tuning.

![Accuracy](https://img.shields.io/badge/Test_Accuracy-95.56%25-0D9488)
![F1](https://img.shields.io/badge/Macro_F1-95.58%25-blue)
![Classes](https://img.shields.io/badge/Classes-5-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

### Model Development

```mermaid
flowchart TD
    A[Processed Dataset] --> B[MobileNetV2 Baseline]
    B --> C[Hyperparameter Tuning]
    C --> D[Best Configuration: EXP_09]
    D --> E[Partial Backbone Fine-Tuning]
    E --> F[Validation-Based Model Selection]
    F --> G[Independent Test Evaluation]
    G --> H[Prediction Error Analysis]
    H --> I[Exported Classification Model]
```

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | MobileNetV2 |
| Pretrained weights | ImageNet |
| Input dimensions | 224 × 224 × 3 |
| Output classes | 5 |
| Best tuning experiment | EXP_09 |
| Tuned learning rate | 0.003 |
| Dropout rate | 0.5 |
| Fine-tuning learning rate | 0.00001 |
| Batch size | 32 |
| Optimizer | Adam |
| Model selection metric | Macro F1-score |
| Random seed | 42 |

### Model Performance Comparison

| Model | Validation Accuracy | Macro F1 | Validation Loss |
|---|---:|---:|---:|
| Baseline MobileNetV2 | 93.33% | 93.30% | 0.2196 |
| Hyperparameter Tuned | 93.33% | 93.32% | 0.1983 |
| Fine-Tuned MobileNetV2 | **94.44%** | **94.44%** | **0.1942** |

### Final Test Performance

| Metric | Result |
|---|---:|
| Test Accuracy | **95.56%** |
| Macro Precision | 95.67% |
| Macro Recall | 95.56% |
| Macro F1-Score | **95.58%** |
| Test Loss | 0.1586 |
| Correct Predictions | 86/90 |
| Incorrect Predictions | 4/90 |

### Confusion Matrix

<p align="center">
  <img src="assets/supervised/test_confusion_matrix.png" width="100%">
</p>

### Per-Class Performance

<p align="center">
  <img src="assets/supervised/test_class_performance.png" width="95%">
</p>

### Fine-Tuning Performance

<p align="center">
  <img src="assets/supervised/fine_tuning_learning_curves.png" width="95%">
</p>

<details>
<summary><b>View Prediction Error Analysis</b></summary>

<br>

<p align="center">
  <img src="assets/supervised/misclassified_images.png" width="75%">
</p>

Four test images were incorrectly classified.
Possible contributing factors include clothing shape,
visual similarity, fabric appearance, and background
characteristics.

Two incorrect predictions had confidence scores
above 90%, highlighting potential model overconfidence.

</details>

<details>
<summary><b>Model Export and Reproducibility</b></summary>

<br>

The final trained model was exported in Keras format.

- Model size: 18.38 MB
- Complete model package: 16.67 MB
- Preprocessing validation: 10/10 samples matched
- Model checksum: Verified
- Archive integrity: Passed

The exported package includes the trained model,
reusable inference script, class mapping,
preprocessing configuration, evaluation results,
and software dependencies.

</details>

### Implementation Notebook

[View Supervised Learning Notebook](notebooks/03_supervised_learning.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/03_supervised_learning.ipynb)

### Limitations

The model was evaluated on a small curated dataset
containing five clothing categories. Performance on
larger and more diverse external datasets has not
been established.

Prediction confidence does not guarantee correctness.

### Dataset Distribution

| Clothing Type | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| T-Shirt | 84 | 18 | 18 | 120 |
| Pants | 84 | 18 | 18 | 120 |
| Dress | 84 | 18 | 18 | 120 |
| Shorts | 84 | 18 | 18 | 120 |
| Outerwear | 84 | 18 | 18 | 120 |
| **Total** | **420** | **90** | **90** | **600** |

### Preprocessing Configuration

| Parameter | Configuration |
|---|---|
| Image dimensions | 224 × 224 × 3 |
| Colour mode | RGB |
| Storage format | PNG |
| Resizing method | Aspect-ratio-preserving padding |
| Padding colour | Neutral grey (128, 128, 128) |
| Model input range | [-1, 1] |
| Model input type | Float32 |
| Dataset split | 70:15:15 |
| Augmentation | Online, training only |
| Random seed | 42 |

### Exploratory Data Analysis

<p align="center">
  <img src="assets/preprocessing/eda_dashboard.png"
       width="850" alt="EDA Dashboard">
</p>

### Stratified Dataset Distribution

<p align="center">
  <img src="assets/preprocessing/split_distribution.png"
       width="850" alt="Dataset Split Distribution">
</p>

### Image Resizing Comparison

<p align="center">
  <img src="assets/preprocessing/resize_method_comparison.png"
       width="750" alt="Image Resizing Comparison">
</p>

### Pixel Normalization

<p align="center">
  <img src="assets/preprocessing/normalization_comparison.png"
       width="850" alt="Pixel Normalization">
</p>

### Training Data Augmentation

| Transformation | Configuration |
|---|---|
| Horizontal flip | Enabled |
| Rotation | ±5 degrees |
| Brightness | ±6% of pixel range |
| Contrast | ±10% |

<p align="center">
  <img src="assets/preprocessing/augmentation_preview.png"
       width="750" alt="Training Data Augmentation">
</p>

### Validation Results

| Validation | Result |
|---|---|
| Processed image integrity | 600/600 passed |
| Data splitting validation | 10/10 passed |
| Augmentation validation | 7/7 passed |
| Final preprocessing validation | 18/18 passed |
| Original hash overlap | 0 |
| Processed pixel overlap | 0 |
| Dataset archive integrity | Passed |

No exact image overlap was detected between
dataset partitions.

The original cleaned dataset remains unchanged.
Normalization and random augmentation are applied
during model input preparation, with augmentation
restricted to training.

### Supporting Files

- [Class Mapping](reports/preprocessing/class_mapping.json)
- [Split Configuration](reports/preprocessing/split_config.json)
- [Preprocessing Configuration](reports/preprocessing/preprocessing_config.json)
- [Augmentation Configuration](reports/preprocessing/augmentation_config.json)
- [Final Validation Report](reports/preprocessing/final_preprocessing_validation.csv)
- [Preprocessing Summary](reports/preprocessing/final_preprocessing_summary.csv)
- [Python Requirements](requirements_phase2.txt)

### Implementation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamsirIsmail/Clothing-Types-Machine-Learning-Assignment/blob/main/notebooks/02_data_preprocessing.ipynb)

</details>


## Implementation Notebooks

| Phase | Notebook | Status |
|---|---|---|
| 01 | [Data Collection & Cleaning](notebooks/01_data_collection.ipynb) | Completed |
| 02 | [Data Preprocessing](notebooks/02_data_preprocessing.ipynb) | Completed |
| 03 | Supervised Learning | In Progress |
| 04 | Unsupervised Learning | Planned |
| 05 | Explainable AI | Planned |
| 06 | Comparative Analysis | Planned |


## Repository Structure

```text
Clothing-Types-Machine-Learning-Assignment/
│
├── assets/
│   ├── preprocessing/
│   ├── final_class_distribution.png
│   └── final_dataset_samples.png
│
├── documentation/
│   ├── AI_Prompt_Log.md
│   └── DATASET_LICENSE.txt
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   └── 02_data_preprocessing.ipynb
│
├── reports/
│   └── preprocessing/
│
├── .gitignore
├── README.md
├── requirements_phase1.txt
└── requirements_phase2.txt
```

The repository contains implementation notebooks,
technical documentation, visualizations, and
experiment configurations.

The raw, cleaned, and processed datasets are stored
separately in Google Drive.

## Project Progress

- [x] Project setup
- [x] Dataset acquisition
- [x] Clothing class selection
- [x] Automated data quality assessment
- [x] Duplicate verification
- [x] Human visual label verification
- [x] Final dataset selection
- [x] Dataset validation and export
- [x] Phase 1 reproducibility documentation
- [ ] GitHub integration
- [ ] Data preprocessing
- [ ] Supervised model training
- [ ] Hyperparameter tuning
- [ ] K-Means clustering
- [ ] Explainable AI implementation
- [ ] Comparative analysis
- [ ] Final documentation

## Reproducibility

The project maintains reproducibility through:

- Fixed random seed of 42
- Recorded dataset source version and Git commit
- Documented image selection criteria
- SHA-256 image integrity records
- Persistent human review decisions
- Dataset manifests
- Recorded Python library versions
- Separate raw and cleaned datasets

The finalized dataset and its accompanying documentation are preserved as a ZIP archive for subsequent machine learning experiments.


## Academic Integrity

This repository is maintained for academic and educational purposes.

AI tools are used to assist code implementation, debugging, documentation, and dataset screening.

Final dataset inclusion decisions are based on human verification.

AI usage is documented transparently and is subject to the academic integrity requirements of SAIA 2113.


### Supporting Documentation

- [AI Prompt Log](documentation/AI_Prompt_Log.md)
- [Dataset Licence](documentation/DATASET_LICENSE.txt)
- [Original Dataset Repository](https://github.com/alexeygrigorev/clothing-dataset-small)
- [Creative Commons CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)


## Acknowledgements

- Universiti Teknologi Malaysia — Faculty of Artificial Intelligence
- SAIA 2113 Machine Learning
- Alexey Grigorev — Clothing Dataset
- Open-source Python and machine learning communities

---

**Clothing Types Classification**

Universiti Teknologi Malaysia · Machine Learning · 2026/2027
