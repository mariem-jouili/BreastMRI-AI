
# BreastMRI-AI

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Keras](https://img.shields.io/badge/Keras-CNN-red)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![Status](https://img.shields.io/badge/Status-Academic%20Project-green)

## 1. Project Overview

BreastMRI-AI is an academic deep learning project
designed to investigate automated breast MRI image
classification into four ACR categories:

- ACR2
- ACR3
- ACR4
- ACR5

The project compares three deep learning approaches
and integrates explainable artificial intelligence
through Grad-CAM.

A local Streamlit application provides an interactive
interface for image classification and visualization.

> This project is intended exclusively for academic
> and research purposes. It is not a medical
> diagnostic tool.

## 2. Project Objectives

- Explore and analyze a breast MRI dataset.
- Implement an image preprocessing pipeline.
- Reduce data leakage through group-aware splitting.
- Train and compare three deep learning approaches.
- Evaluate classification performance.
- Track experiments using MLflow.
- Interpret model predictions using Grad-CAM.
- Develop an interactive Streamlit application.
- Ensure medical data confidentiality.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Image Processing | OpenCV, TensorFlow |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Explainable AI | Grad-CAM |
| Experiment Tracking | MLflow |
| User Interface | Streamlit |
| Training Environment | Google Colab, NVIDIA Tesla T4 |
| Development Environment | PyCharm |
| Version Control | Git, GitHub |

## 4. Dataset

The dataset contains 12,494 breast MRI images
distributed across four ACR categories.

| Class | Number of Images |
|---|---:|
| ACR2 | 3,574 |
| ACR3 | 4,209 |
| ACR4 | 2,670 |
| ACR5 | 2,041 |
| Total | 12,494 |

### Dataset Characteristics

- Image format: JPEG
- Original images: grayscale
- Original dimensions: 226 x 311 or 227 x 311
- Model input dimensions: 160 x 160 x 3
- Number of classes: 4

### Dataset Splitting

| Subset | Images | Percentage |
|---|---:|---:|
| Training | 8,827 | 70.65% |
| Validation | 1,892 | 15.14% |
| Testing | 1,775 | 14.21% |

A group-aware splitting strategy was implemented
using provisional identifiers extracted from image
filenames.

No overlap was detected between the provisional
groups across the three subsets.

However, the correspondence between these groups
and actual patient identities requires confirmation
from the dataset provider.

The dataset is confidential and is not distributed
through this repository.

## 5. Project Architecture

```mermaid
flowchart TD
    A[Confidential MRI Dataset] --> B[Metadata Extraction]
    B --> C[Exploratory Data Analysis]
    C --> D[Group-Aware Data Splitting]
    D --> E[Image Preprocessing]
    E --> F[CNN from Scratch]
    E --> G[MobileNetV2 Transfer Learning]
    E --> H[MobileNetV2 Fine-Tuning]
    F --> I[MLflow Tracking]
    G --> I
    H --> I
    I --> J[Validation and Model Comparison]
    J --> K[Selected Model]
    K --> L[Test Evaluation]
    L --> M[Grad-CAM]
    K --> N[Streamlit Application]
    M --> N
```

## 6. Image Preprocessing

The preprocessing pipeline includes:

1. Image integrity verification.
2. Metadata extraction.
3. Class label encoding.
4. Group-aware dataset splitting.
5. Conversion to three-channel images.
6. Resizing to 160 x 160 pixels with padding.
7. Model-specific normalization.
8. Training-only data augmentation.

Data augmentation includes:

- Random rotation
- Random zoom
- Random translation

Validation and test images are not augmented.

## 7. Deep Learning Models

### 7.1 CNN from Scratch

A custom convolutional neural network trained
directly on the breast MRI dataset.

Main components:

- Convolutional layers
- Batch normalization
- Max pooling
- Global average pooling
- Dense layers
- Dropout
- Softmax output

### 7.2 MobileNetV2 Transfer Learning

A pretrained MobileNetV2 model using ImageNet weights.

The convolutional backbone is frozen while a custom
classification head is trained on the MRI dataset.

### 7.3 MobileNetV2 Fine-Tuning

An optimization approach based on the transfer
learning model.

Selected upper layers of the pretrained backbone
are unfrozen and trained using a reduced learning
rate.

Batch normalization layers remain frozen during
fine-tuning.

## 8. Training Strategy

The training pipeline uses:

- Adam optimizer
- Sparse categorical cross-entropy
- Early stopping
- Model checkpointing
- Learning rate reduction
- Mixed precision training on GPU
- MLflow experiment tracking

Model selection is based on validation performance,
particularly macro F1-score.

The test set is reserved for final evaluation.

## 9. Model Evaluation

The evaluation methodology includes:

- Accuracy
- Precision
- Recall
- F1-score
- Macro-averaged metrics
- Weighted-averaged metrics
- Confusion matrix
- Learning curves
- Error analysis

### Selected Model

CNN from Scratch was selected based on validation
macro F1-score.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 23.44% |
| Macro Precision | 9.33% |
| Macro Recall | 19.91% |
| Macro F1-score | 11.78% |
| Weighted F1-score | 13.69% |

These results are exploratory and indicate limited
generalization performance.

The selected model performs below the test-set
majority-class baseline of approximately 29.75%.

The model is not suitable for clinical use.

## 10. Explainable AI - Grad-CAM

Gradient-weighted Class Activation Mapping
(Grad-CAM) is implemented to visualize regions
contributing to model predictions.

The explainability pipeline generates:

- Original preprocessed image
- Grad-CAM heatmap
- Heatmap overlay

Both correctly and incorrectly classified examples
are investigated.

Grad-CAM does not establish the presence or
location of a medical lesion.

Medical images and Grad-CAM visualizations are
excluded from the public repository.

## 11. Experiment Tracking with MLflow

MLflow is used to track:

- Model architectures
- Hyperparameters
- Training metrics
- Validation metrics
- Training duration
- Model checkpoints

Six training runs were recorded across the three
modeling approaches.

The MLflow database and trained model artifacts
are stored privately.

## 12. Streamlit Application

The local application provides:

- JPEG image upload
- Original image visualization
- Preprocessed image visualization
- Predicted ACR category
- Classification scores for all four classes
- Score distribution chart
- Grad-CAM heatmap
- Grad-CAM overlay
- Model performance information
- Medical disclaimer

The application is designed for academic
demonstration only.

## 13. Repository Structure

```text
BreastMRI-AI/
|
|-- app/
|   `-- app.py
|
|-- notebooks/
|   `-- BreastMRI_AI_Training.ipynb
|
|-- src/
|   |-- preprocessing/
|   |   |-- analyze_dataset.py
|   |   |-- build_metadata.py
|   |   `-- split_dataset.py
|   |
|   `-- utils/
|       |-- inspect_dataset.py
|       |-- inspect_patients.py
|       |-- audit_notebook.py
|       `-- clean_notebook.py
|
|-- .gitignore
|-- requirements.txt
`-- README.md
```

The following directories and files are maintained
locally and excluded from Git:

- data/
- models/
- results/
- experiments/
- reports/figures/
- training_histories.json

## 14. Installation

### Prerequisites

- Python 3.12
- Git
- Authorized access to the dataset and model artifacts

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 15. Run the Application

Place the authorized trained model at:

```text
models/best_model.keras
```

Launch Streamlit:

```bash
python -m streamlit run app/app.py --server.address 127.0.0.1
```

Open:

http://127.0.0.1:8501

The trained model is not included in the repository.

## 16. Run MLflow Locally

Place the authorized MLflow database at:

```text
experiments/mlflow_backup.db
```

Launch MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///experiments/mlflow_backup.db --port 5000
```

Open:

http://127.0.0.1:5000

Historical metrics and parameters are available
through the database. Original Colab artifact paths
may not be accessible locally.

## 17. Data Privacy and Security

Medical data confidentiality is a fundamental
requirement of this project.

The repository excludes:

- Raw medical images
- Patient identifiers
- Dataset metadata and split files
- Trained model weights
- Individual predictions
- Medical visualizations
- MLflow databases
- Private experimental artifacts

Notebook outputs are removed before publication.

The dataset must not be redistributed without
explicit authorization from its provider.

## 18. Limitations

The main limitations identified are:

- Limited generalization performance.
- Overfitting during model training.
- Class imbalance.
- Possible learning of non-clinical image features.
- Limited number of independent patient groups.
- Provisional patient grouping requiring confirmation.
- Uncalibrated classification scores.
- Absence of external clinical validation.

The results must not be interpreted as evidence
of clinical effectiveness.

## 19. Future Improvements

- Confirm patient-level identifiers.
- Increase dataset diversity.
- Investigate class-weighted training.
- Explore clinically relevant regions of interest.
- Reduce the influence of technical annotations.
- Investigate alternative CNN architectures.
- Apply probability calibration.
- Perform patient-level cross-validation.
- Conduct independent external validation.

## 20. References

1. Sandler et al. (2018).
   MobileNetV2: Inverted Residuals and Linear Bottlenecks.
   CVPR.
   https://arxiv.org/abs/1801.04381

2. Selvaraju et al. (2017).
   Grad-CAM: Visual Explanations from Deep Networks
   via Gradient-Based Localization.
   ICCV.
   https://arxiv.org/abs/1610.02391

3. He et al. (2016).
   Deep Residual Learning for Image Recognition.
   CVPR.
   https://arxiv.org/abs/1512.03385

## 21. Author

**Mariem JOUILI**

5th-year Data Science Engineering Student

Ecole Polytechnique de Sousse, Tunisia

Academic Year: 2026-2027

## 22. Disclaimer

BreastMRI-AI is an experimental academic project.

It is not a certified medical device and must not
be used for diagnosis, screening, treatment
decisions, or clinical recommendations.
