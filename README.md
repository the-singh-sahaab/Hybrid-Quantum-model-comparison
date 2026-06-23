<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/PennyLane-Quantum-6C3483?style=for-the-badge&logo=data:image/png;base64,iVBORw0KGgo=&logoColor=white" />
  <img src="https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey?style=for-the-badge" />
</p>

# 🍎 Apple Leaf Disease Classification

### A Comprehensive Comparative Study of Classical ML, Deep Learning, Vision Transformers, and Hybrid Quantum-Classical Models

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Disease Classes](#-disease-classes)
- [Project Structure](#-project-structure)
- [Models Implemented](#-models-implemented)
- [Results & Comparison](#-results--comparison)
- [Key Findings](#-key-findings)
- [Output Visualizations](#-output-visualizations)
- [Setup & Installation](#-setup--installation)
- [How to Run](#-how-to-run)
- [License](#-license)

---

## 🔬 Overview

This project presents a **comprehensive benchmarking study** for apple leaf disease classification, evaluating **12 distinct models** spanning four paradigms of machine learning:

| Paradigm | Models |
|---|---|
| **Classical Machine Learning** | SVM, XGBoost, Naive Bayes |
| **Classical Deep Learning** | Dense CNN, AlexNet, VGGNet-16 |
| **Vision Transformers** | ViT (Vision Transformer), Swin Transformer |
| **Quantum-Hybrid Models** | QViT, QResNet, QCNN, **VQE + QViT** |
| **Object Detection** | YOLOv26 |

The **key innovation** is the **VQE Pre-trained Quantum Vision Transformer (VQE+QViT)**, which uses Variational Quantum Eigensolver (VQE) to pre-train quantum circuit weights before fine-tuning — analogous to BERT-style pretraining in NLP. This approach achieves a state-of-the-art **99.69% test accuracy** on the apple leaf disease dataset, outperforming all classical and other quantum-hybrid baselines.

---

## 📊 Dataset

| Property | Detail |
|---|---|
| **Source** | [Roboflow Universe — Apple Leaf v4](https://universe.roboflow.com/hybrid-8qcv7/apple-leaf-5rlik-1zwvv/dataset/4) |
| **Total Images** | 4,006 |
| **Annotation Format** | YOLO26 (bounding box + class label) |
| **Splits** | Train / Validation / Test |
| **Classes** | 9 disease categories |
| **License** | CC BY 4.0 |
| **Pre-processing** | Resized to 224×224 (or 227×227 for AlexNet) |
| **Augmentation** | Random flip, rotation, shift, zoom, shear (training only) |

### Data Distribution

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Data_Discription/category_distribution.png" alt="Dataset Category Distribution" width="700"/>
</p>

---

## 🦠 Disease Classes

The dataset covers **9 categories** of apple leaf conditions:

| # | Class | Description |
|---|---|---|
| 0 | **Alternaria Leaf Spot** | Fungal infection causing circular brown lesions with concentric rings |
| 1 | **Brown Spot** | Necrotic brown patches caused by *Marssonina coronaria* |
| 2 | **Frogeye Leaf Spot** | Small circular spots with tan centers and purple borders |
| 3 | **Grey Spot** | Irregular grey-brown lesions on leaf surface |
| 4 | **Healthy** | No visible disease symptoms |
| 5 | **Mosaic** | Viral infection causing mottled yellow-green patterns |
| 6 | **Powdery Mildew** | White powdery fungal coating on leaves |
| 7 | **Rust** | Orange-yellow pustules caused by *Gymnosporangium* |
| 8 | **Scab** | Olive-green to brown velvety lesions from *Venturia inaequalis* |

---

## 📁 Project Structure

```
upload/
├── .gitignore                          # Ignores saved models, caches, archives
├── README.md                           # This file
│
├── dataset/                            # Raw dataset (Roboflow YOLO format)
│   ├── data.yaml                       # Dataset configuration
│   ├── train/                          # Training images & labels
│   ├── valid/                          # Validation images & labels
│   └── test/                           # Test images & labels
│
├── models/                             # All model implementations & outputs
│   ├── models_index.txt                # Index of all models & training code
│   │
│   ├── Alexnet/                        # Dense AlexNet (TensorFlow/Keras)
│   │   ├── DL_alexnet.py              # Training script
│   │   ├── alexnet_detailed_analysis.png
│   │   ├── alexnet_performance_comprehensive.png
│   │   └── alexnet_performance_matrix.png
│   │
│   ├── CNN/                            # Dense CNN (TensorFlow/Keras)
│   │   ├── DL_CNN.py                  # Training script
│   │   ├── cnn_detailed_analysis.png
│   │   ├── cnn_performance_comprehensive.png
│   │   └── cnn_performance_matrix.png
│   │
│   ├── Navie/                          # Naive Bayes Classifier
│   │   ├── Navie_bayes.py             # Training script
│   │   ├── main.py                    # Alternative entry point
│   │   ├── advanced_analysis.png
│   │   └── model_performance_comprehensive.png
│   │
│   ├── QResnet/                        # Hybrid Quantum ResNet (PyTorch + PennyLane)
│   │   ├── Qrenet.py                  # Training script
│   │   ├── QCNN.py                    # Quantum CNN variant
│   │   ├── hybrid_quantum_resnet_results.png
│   │   └── qresnet_performance_matrix.png
│   │
│   ├── QViT/                           # Hybrid Quantum ViT (PyTorch + PennyLane)
│   │   ├── QViT.py                    # Training script
│   │   ├── quantum_vit_results.png
│   │   └── qvit_performance_matrix.png
│   │
│   ├── VGGNet/                         # VGGNet-16 (PyTorch)
│   │   ├── VGGNET16.py                # Training script
│   │   ├── vggnet_advanced_results.png
│   │   ├── vggnet_results.png
│   │   └── vgg16_performance_matrix.png
│   │
│   ├── VQE+QVIT/                      # VQE Pre-trained QViT ⭐ (Best Model)
│   │   ├── QVIT-VQE.py               # Training script
│   │   ├── info.txt                   # Architecture documentation
│   │   ├── vqe_convergence.png
│   │   └── hybrid/                    # Hybrid model v6 outputs
│   │       ├── mian.py                # Main training script (v6)
│   │       ├── vqe_qvit_results.png
│   │       ├── vqe_qvit_performance_matrix.png
│   │       └── vqe_convergence.png
│   │
│   ├── ViT/                            # Vision Transformer (PyTorch)
│   │   ├── ViT.py                     # Training script
│   │   ├── vit_results.png
│   │   ├── vit_performance_matrix.png
│   │   └── appleleaf/                 # Dataset copy (YOLO format)
│   │
│   ├── svmm/                           # Support Vector Machine
│   │   ├── SVM.py                     # Training script (root level)
│   │   ├── svm.py                     # Training script (folder level)
│   │   ├── svm_results.png
│   │   └── svm_performance_matrix.png
│   │
│   ├── swin/                           # Swin Transformer (TensorFlow/Keras)
│   │   ├── main_swin_transformer.py   # Training script
│   │   ├── confusion_matrix.png
│   │   ├── dataset_distribution_report.png
│   │   └── good_98/                   # Best run (98% accuracy)
│   │       ├── training_curves_swin.png
│   │       └── swin_performance_matrix.png
│   │
│   ├── XGBOOST/                        # XGBoost Classifier
│   │   ├── XGBoost.py                 # Training script (root level)
│   │   ├── xgboost_main.py            # Training script (folder level)
│   │   ├── confusion_matrices.png
│   │   ├── feature_importance.png
│   │   └── xgboost_performance_matrix.png
│   │
│   └── yolo/                           # YOLOv26 Object Detection
│       ├── main_yolo_26.py            # Training script
│       └── yolo/                      # YOLO run outputs
│           ├── confusion_matrix_yolo.png
│           ├── dataset_distribution.png
│           └── summary_report.png
│
├── results/                            # Cross-model evaluation
│   ├── evaluation_summary.csv          # All models accuracy table
│   ├── train_vs_test_acc.png
│   ├── f1_per_model.png
│   ├── it_vs_acc.png
│   └── *_cm.png                       # Per-model confusion matrices
│
├── Final_Hybrid_model_conclusion_result/   # Final comparative analysis
│   ├── Data_Discription/              # Dataset distribution visuals
│   ├── model_hybrid_result/           # VQE+QViT detailed outputs
│   │   ├── Hybrid_models_single_result.py
│   │   ├── confusion_matrix_normalized.png
│   │   ├── roc_curves.png
│   │   ├── training_history_combined.png
│   │   └── summary_table.csv
│   └── Combine_comparision/           # All-model comparison
│       ├── combine.py                 # Comparison script
│       ├── comparison_table.csv
│       ├── radar_comparison.png
│       ├── combined_panel_2x2.png
│       ├── f1_comparison_bar.png
│       └── perclass_*_heatmap.png
│
└── yolo_annotated_output/             # Sample YOLO detection outputs
    └── annotated_*.jpg                # Annotated leaf images
```

---

## 🧠 Models Implemented

### Classical Machine Learning

#### 1. Support Vector Machine (SVM)
- **Framework**: scikit-learn
- **Features**: PCA-reduced pixel features
- **Kernel**: RBF
- **Test Accuracy**: 85.09%

#### 2. XGBoost
- **Framework**: XGBoost + scikit-learn
- **Features**: Flattened pixel features with StandardScaler
- **Test Accuracy**: 80.75%

#### 3. Naive Bayes
- **Framework**: scikit-learn
- **Approach**: Gaussian Naive Bayes on dense feature vectors

---

### Classical Deep Learning

#### 4. Dense CNN
- **Framework**: TensorFlow / Keras
- **Architecture**: 4-block CNN (64→128→256→512 filters), BatchNorm, Dropout
- **Optimizer**: Adam (lr=0.0001)
- **Test Accuracy**: 95.03%

#### 5. Dense AlexNet
- **Framework**: TensorFlow / Keras
- **Architecture**: Classic AlexNet adapted for 227×227 input
- **Input Size**: 227 × 227
- **Test Accuracy**: 94.41%

#### 6. VGGNet-16
- **Framework**: PyTorch (torchvision pretrained)
- **Architecture**: VGG-16 with fine-tuned classifier head
- **Test Accuracy**: **98.14%**

---

### Vision Transformers

#### 7. Vision Transformer (ViT)
- **Framework**: PyTorch (torchvision `vit_b_16`)
- **Architecture**: ViT-B/16 pretrained on ImageNet, fine-tuned classifier
- **Test Accuracy**: 95.65%

#### 8. Swin Transformer
- **Framework**: TensorFlow / Keras
- **Architecture**: Swin Transformer with shifted-window self-attention
- **Test Accuracy**: **97.52%**

---

### Quantum-Hybrid Models

#### 9. Quantum Vision Transformer (QViT)
- **Framework**: PyTorch + PennyLane
- **Architecture**: ViT-B/16 backbone → Pre-Quantum MLP (768→8) → 8-qubit StronglyEntanglingLayers → Classifier
- **Quantum**: 8 qubits, 4 variational layers, AngleEmbedding + PauliZ measurements
- **Test Accuracy**: 86.96%

#### 10. Quantum ResNet (QResNet)
- **Framework**: PyTorch + PennyLane
- **Architecture**: ResNet backbone → Quantum layer → Classifier
- **Test Accuracy**: **98.14%**

#### 11. Quantum CNN (QCNN)
- **Framework**: PyTorch + PennyLane
- **Architecture**: Quantum convolutional variant

#### 12. VQE Pre-trained QViT (VQE+QViT) ⭐
- **Framework**: PyTorch + PennyLane
- **Architecture**: Two-phase training:
  - **Phase 1 — VQE Pre-training**: Build data-driven Hamiltonian from class covariance → VQE finds optimal ansatz weights θ*
  - **Phase 2 — QViT Fine-tuning**: Initialize quantum layer with θ*, unfreeze last 2 ViT blocks, use enriched PauliZ + ZZ correlator measurements
- **Innovation**: VQE-warmed weights combat barren plateaus — analogous to BERT pretraining in NLP
- **Test Accuracy**: **99.69%** 🏆

---

### Object Detection

#### 13. YOLOv26
- **Framework**: Ultralytics YOLOv26
- **Task**: Object detection + classification
- **Test Accuracy**: 97.52%

---

## 📈 Results & Comparison

### Overall Model Performance (Ranked by Test Accuracy)

| Rank | Model | Train Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1 (%) | Inference (ms) | Parameters (M) |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **VQE+QViT (v6)** | 99.55 | **99.69** | 99.74 | 99.78 | 99.76 | 153.10 | 86.65 |
| 🥈 | QResNet | 99.66 | 98.14 | 98.25 | 98.10 | 98.07 | 86.23 | 26.81 |
| 🥉 | VGGNet | 98.84 | 98.14 | 98.30 | 98.07 | 98.11 | 100.94 | 134.31 |
| 4 | YOLO | 99.60 | 97.52 | 97.54 | 97.30 | 97.39 | 48.41 | — |
| 5 | Swin Transformer | 99.69 | 97.52 | 97.69 | 97.30 | 97.35 | 66.21 | 27.53 |
| 6 | ViT | 99.38 | 95.65 | 95.86 | 95.64 | 95.56 | 140.46 | 86.20 |
| 7 | CNN (best) | 95.55 | 95.03 | 95.44 | 95.27 | 95.24 | 77.14 | 110.94 |
| 8 | AlexNet (best) | 97.50 | 94.41 | 93.86 | 94.56 | 93.93 | 9.58 | 62.53 |
| 9 | QViT | 94.44 | 86.96 | 87.38 | 86.50 | 86.32 | 189.72 | 86.20 |
| 10 | SVM | 97.39 | 85.09 | 84.72 | 85.83 | 84.88 | 32.37 | — |
| 11 | XGBoost | 90.64 | 80.75 | 82.44 | 80.71 | 80.72 | 6.64 | — |

### VQE+QViT Per-Class Performance (Best Model)

| Class | Precision | Recall | F1-Score | Support |
|---|:---:|:---:|:---:|:---:|
| Alternaria Leaf Spot | 1.0000 | 1.0000 | 1.0000 | 30 |
| Brown Spot | 1.0000 | 1.0000 | 1.0000 | 28 |
| Frogeye Leaf Spot | 1.0000 | 1.0000 | 1.0000 | 38 |
| Grey Spot | 1.0000 | 1.0000 | 1.0000 | 25 |
| Healthy | 1.0000 | 1.0000 | 1.0000 | 44 |
| Mosaic | 1.0000 | 1.0000 | 1.0000 | 26 |
| Powdery Mildew | 1.0000 | 0.9800 | 0.9899 | 50 |
| Rust | 1.0000 | 1.0000 | 1.0000 | 37 |
| Scab | 0.9767 | 1.0000 | 0.9882 | 42 |
| **Overall** | **99.74** | **99.78** | **99.76** | **320** |

---

## 🔑 Key Findings

1. **VQE+QViT dominates all metrics** — 99.69% test accuracy with near-perfect per-class performance. The VQE pre-training strategy provides physically meaningful quantum weight initialization, effectively combating the barren plateau problem that plagues vanilla quantum circuits.

2. **Quantum-classical hybrids show clear promise** — QResNet (98.14%) matches VGGNet while using only 20% of its parameters (26.8M vs 134.3M). This demonstrates quantum layers can achieve parameter-efficient representations.

3. **Vanilla QViT underperforms** — Without VQE pre-training, QViT achieves only 86.96%, confirming that random initialization of quantum circuits leads to trainability issues. The VQE pre-training provides a +12.73% accuracy boost.

4. **Classical DL remains competitive** — VGGNet (98.14%) and Swin Transformer (97.52%) are strong baselines, showing that pretrained classical architectures still deliver excellent results.

5. **Traditional ML lags significantly** — SVM (85.09%) and XGBoost (80.75%) lack the representational power for fine-grained disease classification, confirming the advantage of learned feature representations.

6. **Inference speed trade-offs** — AlexNet is fastest (9.58ms) but least accurate among DL models; YOLO offers the best speed-accuracy balance (97.52% at 48.41ms).

---

## 📊 Output Visualizations

### Combined Model Comparison Panel

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/combined_panel_2x2.png" alt="Combined Comparison Panel" width="900"/>
</p>

### Radar Comparison (All Models)

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/radar_comparison.png" alt="Radar Comparison" width="700"/>
</p>

### F1-Score Comparison

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/f1_comparison_bar.png" alt="F1 Score Comparison" width="700"/>
</p>

### Per-Class Accuracy Heatmap

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/perclass_accuracy_heatmap.png" alt="Per-Class Accuracy Heatmap" width="700"/>
</p>

### Per-Class F1-Score Heatmap

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/perclass_f1_heatmap.png" alt="Per-Class F1 Heatmap" width="700"/>
</p>

### Inference Time vs Accuracy

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/time_vs_accuracy_scatter.png" alt="Time vs Accuracy Scatter" width="700"/>
</p>

### Parameters vs Accuracy

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/params_vs_accuracy.png" alt="Parameters vs Accuracy" width="700"/>
</p>

### Train vs Test Accuracy

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/Combine_comparision/train_vs_test_accuracy.png" alt="Train vs Test Accuracy" width="700"/>
</p>

---

### VQE+QViT (Best Model) — Detailed Results

#### Training History

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/training_history_combined.png" alt="VQE+QViT Training History" width="800"/>
</p>

#### Confusion Matrix (Normalized)

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/confusion_matrix_normalized.png" alt="VQE+QViT Normalized Confusion Matrix" width="600"/>
</p>

#### ROC Curves

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/roc_curves.png" alt="VQE+QViT ROC Curves" width="600"/>
</p>

#### Precision-Recall Curves

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/precision_recall_curves.png" alt="VQE+QViT Precision-Recall Curves" width="600"/>
</p>

#### Per-Class Metrics

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/per_class_metrics_bar.png" alt="VQE+QViT Per-Class Metrics" width="700"/>
</p>

#### Accuracy & Loss Slope per Epoch

<p align="center">
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/accuracy_vs_epoch.png" alt="Accuracy vs Epoch" width="45%"/>
  <img src="Final_Hybrid_model_conclusion_result/model_hybrid_result/loss_vs_epoch.png" alt="Loss vs Epoch" width="45%"/>
</p>

---

### YOLO Detection Samples

<p align="center">
  <img src="yolo_annotated_output/annotated_Alternaria-leaf-spot-108-_jpg.rf.4f77540aa8b438f60ddde82b8ec9468b.jpg" alt="Alternaria Leaf Spot Detection" width="30%"/>
  <img src="yolo_annotated_output/annotated_Brown-spot-217-_jpg.rf.c078aee66e164c36dee0273bea6ae290.jpg" alt="Brown Spot Detection" width="30%"/>
  <img src="yolo_annotated_output/annotated_Frogeye-leaf-spot-111-_jpg.rf.a09daf14fa72d3808539d142eb265b1d.jpg" alt="Frogeye Leaf Spot Detection" width="30%"/>
</p>
<p align="center">
  <img src="yolo_annotated_output/annotated_Powdery-mildew-1261-_jpg.rf.9f6f9d3c36deb88d6895a259c3a9e3d5.jpg" alt="Powdery Mildew Detection" width="30%"/>
  <img src="yolo_annotated_output/annotated_Rust-1225-_jpg.rf.6c612534fe518fb4cd609ace193c7f89.jpg" alt="Rust Detection" width="30%"/>
  <img src="yolo_annotated_output/annotated_Scab-1377-_jpg.rf.5e06f070d4c0118dbb9e7d5de305f480.jpg" alt="Scab Detection" width="30%"/>
</p>

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended for deep learning models)

### Dependencies

```bash
# Core ML / DL
pip install torch torchvision torchaudio
pip install tensorflow keras
pip install scikit-learn xgboost

# Quantum Computing
pip install pennylane pennylane-lightning

# Data & Visualization
pip install numpy pandas matplotlib seaborn
pip install Pillow pyyaml tqdm

# Object Detection
pip install ultralytics
```

### Dataset Setup

1. Download the dataset from [Roboflow](https://universe.roboflow.com/hybrid-8qcv7/apple-leaf-5rlik-1zwvv/dataset/4)
2. Extract to `dataset/` directory
3. Verify `dataset/data.yaml` points to correct train/val/test paths

---

## 🚀 How to Run

Each model has its own training script inside its respective folder:

```bash
# Classical ML
python models/svmm/SVM.py
python models/XGBOOST/XGBoost.py
python models/Navie/Navie_bayes.py

# Classical Deep Learning
python models/CNN/DL_CNN.py
python models/Alexnet/DL_alexnet.py
python models/VGGNet/VGGNET16.py

# Vision Transformers
python models/ViT/ViT.py
python models/swin/main_swin_transformer.py

# Quantum-Hybrid Models
python models/QViT/QViT.py
python models/QResnet/Qrenet.py
python models/VQE+QVIT/QVIT-VQE.py

# Object Detection
python models/yolo/main_yolo_26.py

# Final Comparison & Analysis
python Final_Hybrid_model_conclusion_result/Combine_comparision/combine.py
python Final_Hybrid_model_conclusion_result/model_hybrid_result/Hybrid_models_single_result.py
```

> **Note**: Quantum models require significant computation time. Training on CPU may take several hours. GPU acceleration is strongly recommended for all deep learning models.

> **Note**: Update the `YAML_PATH` variable in each training script to point to your local `dataset/data.yaml` path before running.

---

## 📄 License

- **Dataset**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — Provided by [Roboflow](https://universe.roboflow.com/hybrid-8qcv7/apple-leaf-5rlik-1zwvv/dataset/4)
- **Code**: Available for academic and research purposes

---

<p align="center">
  <b>Built with ❤️ for advancing Quantum Machine Learning in Agricultural AI</b>
</p>
#   H y b r i d - Q u a n t u m - m o d e l - c o m p a r i s o n  
 #   H y b r i d - Q u a n t u m - m o d e l - c o m p a r i s o n  
 