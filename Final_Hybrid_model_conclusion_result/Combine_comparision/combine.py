#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
  Multi-Model Comparison — Apple Leaf Disease Classification
================================================================================
  Evaluates 13 models and produces publication-quality comparison plots,
  heatmaps, radar charts, metric-delta slopes, and summary tables.

  Models (13):
    SVM, Swin Transformer, VGGNet, ViT, VQE+QViT (v6), XGBoost, YOLO,
    QViT, QResNet, CNN (best), CNN (final), AlexNet (best), AlexNet (final)

  Note: VQE+QViT (v3) is EXCLUDED.  Only VQE+QViT (v6) from
        models/VQE+QVIT/hybrid/3/ is included.

  Outputs saved to SAVE_DIR  (~17 files: PDFs, PNGs, CSV, JSON).
  Usage:  python combine.py
================================================================================
"""

# ═══════════════════════════════════════════════════════════════════════════════
# 0. AUTO-INSTALL
# ═══════════════════════════════════════════════════════════════════════════════
import subprocess, sys

def _pip(*pkgs):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--quiet"] + list(pkgs)
    )

for pkg, pip_args in [
    ("timm",       ("timm",)),
    ("pennylane",  ("pennylane", "pennylane-lightning")),
    ("ultralytics",("ultralytics",)),
    ("xgboost",    ("xgboost",)),
    ("sklearn",    ("scikit-learn",)),
    ("cv2",        ("opencv-python-headless",)),
    ("skimage",    ("scikit-image",)),
]:
    try:
        __import__(pkg)
    except ImportError:
        _pip(*pip_args)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. IMPORTS
# ═══════════════════════════════════════════════════════════════════════════════
import os, time, random, warnings, pickle, yaml, copy, json, csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

import tensorflow as tf

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    cohen_kappa_score, matthews_corrcoef,
)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
tf.random.set_seed(SEED)

PROJECT_ROOT = Path(r"E:\Project_with_hybrid\hybrid")
DATASET_ROOT = PROJECT_ROOT / "dataset"
YAML_PATH    = DATASET_ROOT / "data.yaml"
SAVE_DIR     = Path(
    r"E:\Project_with_hybrid\hybrid"
    r"\Final_Hybrid_model_conclusion_result\Combine_comparision"
)
SAVE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device : {DEVICE}")
print(f"[INFO] Save dir: {SAVE_DIR}")

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

# --- Dataset config ---
with open(YAML_PATH, "r") as f:
    data_cfg = yaml.safe_load(f)

NUM_CLASSES = data_cfg["nc"]  # 9
RAW_NAMES   = data_cfg["names"]

# Human-readable class names
CLASS_NAME_MAP = {
    '0': 'Alternaria leaf spot',  '1': 'Brown spot',
    '2': 'Frogeye leaf spot',     '3': 'Grey spot',
    '4': 'Healthy',               '5': 'Mosaic',
    '6': 'Powdery mildew',        '7': 'Rust',
    '8': 'Scab',
}
CLASS_NAMES = [CLASS_NAME_MAP.get(n, n) for n in RAW_NAMES]
CLASS_NAMES_SHORT = [
    'Alt. Spot', 'Brown Spot', 'Frogeye', 'Grey Spot',
    'Healthy', 'Mosaic', 'Pwd. Mildew', 'Rust', 'Scab',
]
print(f"[INFO] Classes : {CLASS_NAMES}")

# --- Model visual identities ---
MODEL_SHORT = {
    'SVM': 'SVM',                'Swin Transformer': 'Swin',
    'VGGNet': 'VGGNet',          'ViT': 'ViT',
    'VQE+QViT (v6)': 'VQE+QViT','XGBoost': 'XGBoost',
    'YOLO': 'YOLO',              'QViT': 'QViT',
    'QResNet': 'QResNet',        'CNN (best)': 'CNN-B',
    'CNN (final)': 'CNN-F',      'AlexNet (best)': 'Alex-B',
    'AlexNet (final)': 'Alex-F',
}
MODEL_COLORS = {
    'SVM': '#1f77b4',            'Swin Transformer': '#ff7f0e',
    'VGGNet': '#2ca02c',         'ViT': '#d62728',
    'VQE+QViT (v6)': '#9467bd', 'XGBoost': '#8c564b',
    'YOLO': '#e377c2',           'QViT': '#7f7f7f',
    'QResNet': '#bcbd22',        'CNN (best)': '#17becf',
    'CNN (final)': '#aec7e8',    'AlexNet (best)': '#ffbb78',
    'AlexNet (final)': '#98df8a',
}
MODEL_MARKERS = {
    'SVM': 'o',    'Swin Transformer': 's',   'VGGNet': '^',
    'ViT': 'v',    'VQE+QViT (v6)': 'D',      'XGBoost': 'P',
    'YOLO': 'X',   'QViT': '*',                'QResNet': 'h',
    'CNN (best)': 'd', 'CNN (final)': 'p',
    'AlexNet (best)': 'H', 'AlexNet (final)': '8',
}

# ═══════════════════════════════════════════════════════════════════════════════
# PUBLICATION STYLE
# ═══════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   9,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATASET & TRANSFORMS
# ═══════════════════════════════════════════════════════════════════════════════

class YOLODataset(Dataset):
    """Generic YOLO-format classification dataset."""
    def __init__(self, split, transform=None):
        key_map = {"train": "train", "test": "test", "val": "val"}
        rel = data_cfg.get(key_map.get(split, split), "")
        img_dir = (YAML_PATH.parent / rel.replace("./", "")).resolve()
        if not img_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {img_dir}")
        self.img_files = sorted(
            list(img_dir.glob("*.jpg"))
            + list(img_dir.glob("*.png"))
            + list(img_dir.glob("*.jpeg"))
        )
        self.label_dir = img_dir.parent / "labels"
        self.transform = transform

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        image = Image.open(img_path).convert("RGB")
        label_path = self.label_dir / (img_path.stem + ".txt")
        class_id = 0
        if label_path.exists():
            with open(label_path, "r") as f:
                tok = f.readline().strip().split()
                if tok:
                    class_id = int(tok[0])
        if self.transform:
            image = self.transform(image)
        return image, class_id, str(img_path)


def get_dataset(split, transform=None):
    return YOLODataset(split, transform=transform)


imagenet_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

half_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MODEL BUILDERS  (13 models — VQE+QViT v3 excluded)
# ═══════════════════════════════════════════════════════════════════════════════

# ---- 4a. SVM -----------------------------------------------------------------
def build_svm():
    folder = PROJECT_ROOT / "models" / "svmm"
    with open(folder / "svm_model.pkl", "rb") as f:
        svm_model = pickle.load(f)
    with open(folder / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(folder / "pca.pkl", "rb") as f:
        pca = pickle.load(f)

    base = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, pooling="avg"
    )
    base.trainable = False

    def predict(img_paths):
        imgs = []
        for p in img_paths:
            img = tf.keras.preprocessing.image.load_img(p, target_size=(224, 224))
            imgs.append(tf.keras.preprocessing.image.img_to_array(img))
        batch = np.array(imgs)
        batch = tf.keras.applications.efficientnet.preprocess_input(batch)
        feats = base.predict(batch, verbose=0)
        feats = pca.transform(feats)
        feats = scaler.transform(feats)
        return svm_model.predict(feats)

    return predict, "svm"


# ---- 4b. Swin Transformer ---------------------------------------------------
def build_swin():
    import timm
    model = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=False, num_classes=9
    )
    ckpt = torch.load(
        PROJECT_ROOT / "models" / "swin" / "good_98" / "swin_balanced_best.pth",
        map_location="cpu",
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(DEVICE)
    return model


# ---- 4c. VGGNet -------------------------------------------------------------
def build_vgg():
    model = models.vgg16_bn(weights=None)
    model.classifier = nn.Sequential(
        nn.Linear(25088, 4096), nn.ReLU(inplace=True), nn.Dropout(0.6),
        nn.Linear(4096, 4096),  nn.ReLU(inplace=True), nn.Dropout(0.6),
        nn.Linear(4096, 9),
    )
    sd = torch.load(
        PROJECT_ROOT / "models" / "VGGNet" / "apple_leaf_vgg16_best.pth",
        map_location="cpu",
    )
    model.load_state_dict(sd)
    model.eval().to(DEVICE)
    return model


# ---- 4d. ViT ----------------------------------------------------------------
def build_vit():
    model = models.vit_b_16(weights=None)
    model.heads = nn.Sequential(
        nn.Linear(768, 512), nn.BatchNorm1d(512),
        nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 9),
    )
    sd = torch.load(
        PROJECT_ROOT / "models" / "ViT" / "vit_best_model.pth",
        map_location="cpu",
    )
    model.load_state_dict(sd)
    model.eval().to(DEVICE)
    return model


# ---- 4e. VQE+QViT (v6 ONLY) ------------------------------------------------
PL_AVAILABLE = True
try:
    import pennylane as qml
except ImportError:
    PL_AVAILABLE = False

if PL_AVAILABLE:
    _dev_v6 = qml.device("default.qubit", wires=10)

    @qml.qnode(_dev_v6, interface="torch", diff_method="backprop")
    def _rich_qc_v6(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(10), rotation="Y")
        qml.templates.StronglyEntanglingLayers(weights, wires=range(10))
        local_x = [qml.expval(qml.PauliX(i)) for i in range(10)]
        local_y = [qml.expval(qml.PauliY(i)) for i in range(10)]
        local_z = [qml.expval(qml.PauliZ(i)) for i in range(10)]
        zz = [
            qml.expval(qml.PauliZ(i) @ qml.PauliZ(j))
            for i in range(10) for j in range(i + 1, 10)
        ]
        return local_x + local_y + local_z + zz

    class _V6_VQEQViT(nn.Module):
        def __init__(self, n_classes, n_qubits, n_layers, vqe_weights=None):
            super().__init__()
            self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
            for p in self.vit.parameters():
                p.requires_grad = False
            for block in self.vit.encoder.layers[-6:]:
                for p in block.parameters():
                    p.requires_grad = True
            self.vit.heads = nn.Identity()
            self.pre_quantum = nn.Sequential(
                nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, n_qubits), nn.Tanh(),
            )
            self.classical_bypass = nn.Sequential(
                nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            )
            weight_shapes = {"weights": (n_layers, n_qubits, 3)}
            self.q_layer = qml.qnn.TorchLayer(_rich_qc_v6, weight_shapes)
            if vqe_weights is not None:
                with torch.no_grad():
                    self.q_layer.weights.copy_(vqe_weights)
            quantum_out_dim = n_qubits * 3 + (n_qubits * (n_qubits - 1) // 2)
            self.post_quantum = nn.Sequential(
                nn.Linear(quantum_out_dim + 128, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            x_vit = self.vit(x)
            x_vit = F.dropout(x_vit, p=0.15, training=self.training)
            x_q   = self.pre_quantum(x_vit) * torch.pi
            x_q_out = self.q_layer(x_q)
            x_cls = self.classical_bypass(x_vit)
            combined = torch.cat([x_q_out, x_cls], dim=-1)
            return self.post_quantum(combined)

    def build_vqe_qvit_v6():
        folder = PROJECT_ROOT / "models" / "hybrid_Qvit" / "3"
        if not folder.exists():
            folder = PROJECT_ROOT / "models" / "VQE+QVIT" / "hybrid" / "3"
        vqe_w = torch.load(folder / "vqe_optimal_weights.pt", map_location="cpu")
        model = _V6_VQEQViT(9, 10, 8, vqe_weights=vqe_w)
        sd = torch.load(folder / "vqe_qvit_best.pth", map_location="cpu")
        model.load_state_dict(sd)
        
        # Apply EMA shadow weights
        ema_path = folder / "vqe_qvit_best_ema.pth"
        if ema_path.exists():
            ema_shadow = torch.load(ema_path, map_location="cpu")
            for name, param in model.named_parameters():
                if name in ema_shadow and param.requires_grad:
                    param.data.copy_(ema_shadow[name])
                    
        model.eval().to(DEVICE)
        return model

    # ---- 4f. QViT ------------------------------------------------------------
    N_QUBITS_QV = 8
    N_LAYERS_QV = 4
    _dev_qv = qml.device("default.qubit", wires=N_QUBITS_QV)

    @qml.qnode(_dev_qv, interface="torch")
    def _qc_qvit(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS_QV))
        qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_QV))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS_QV)]

    class HybridQuantumViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit = models.vit_b_16(weights=None)
            self.vit.heads = nn.Identity()
            self.pre_quantum = nn.Sequential(
                nn.Linear(768, 512), nn.ReLU(),
                nn.Linear(512, N_QUBITS_QV), nn.Tanh(),
            )
            ws = {"weights": (N_LAYERS_QV, N_QUBITS_QV, 3)}
            self.q_layer = qml.qnn.TorchLayer(_qc_qvit, ws)
            self.post_quantum = nn.Linear(N_QUBITS_QV, 9)

        def forward(self, x):
            x = self.vit(x)
            x = self.pre_quantum(x) * torch.pi
            x = self.q_layer(x)
            return self.post_quantum(x.float())

    def build_qvit():
        model = HybridQuantumViT()
        sd = torch.load(
            PROJECT_ROOT / "models" / "QViT" / "quantum_vit_best.pth",
            map_location="cpu",
        )
        model.load_state_dict(sd)
        model.eval().to(DEVICE)
        return model

    # ---- 4g. QResNet ---------------------------------------------------------
    N_QUBITS_QR = 8
    _dev_qr = qml.device("default.qubit", wires=N_QUBITS_QR)

    @qml.qnode(_dev_qr, interface="torch")
    def _qnode_qr(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS_QR))
        qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_QR))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS_QR)]

    _ws_qr = {"weights": (4, N_QUBITS_QR, 3)}
    _ql_qr = qml.qnn.TorchLayer(_qnode_qr, _ws_qr)

    class QuantumFiLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_channels = 512
            self.attention = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                nn.Linear(512, N_QUBITS_QR), nn.Tanh(),
            )
            self.fc = nn.Sequential(
                nn.Linear(N_QUBITS_QR, 64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, 512 * 2),
            )

        def forward(self, x):
            B, C, H, W = x.shape
            pooled = self.attention(x) * np.pi
            q_out = _ql_qr(pooled).float()
            film_params = self.fc(q_out)
            scale, shift = torch.chunk(film_params, 2, dim=1)
            scale = scale.view(B, C, 1, 1)
            shift = shift.view(B, C, 1, 1)
            return x * (1 + scale.tanh()) + shift.tanh()

    class HybridQuantumResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = models.resnet50(weights=None)
            self.layer1 = nn.Sequential(
                self.backbone.conv1, self.backbone.bn1, self.backbone.relu, self.backbone.maxpool,
                self.backbone.layer1, self.backbone.layer2,
            )
            self.quantum_film = QuantumFiLM()
            self.layer2 = nn.Sequential(self.backbone.layer3, self.backbone.layer4)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(2048, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.5),
                nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 9),
            )

        def forward(self, x):
            x = self.layer1(x)
            x = self.quantum_film(x)
            x = self.layer2(x)
            x = self.avgpool(x)
            return self.head(x)

    def build_qresnet():
        model = HybridQuantumResNet()
        ckpt = torch.load(
            PROJECT_ROOT / "models" / "QResnet" / "hybrid_quantum_resnet_best.pth",
            map_location="cpu",
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval().to(DEVICE)
        return model


# ---- 4h. XGBoost ------------------------------------------------------------
def build_xgboost():
    import cv2
    from skimage.feature import local_binary_pattern

    folder = PROJECT_ROOT / "models" / "XGBOOST"
    with open(folder / "apple_leaf_xgboost_model.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    with open(folder / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    def _extract(img_path):
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Cannot read {img_path}")
        img = cv2.resize(img, (128, 128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist_r = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()
        hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
        for h in [hist_r, hist_g, hist_b, hist_h, hist_s]:
            h /= (h.sum() + 1e-7)
        mean_rgb = img.mean(axis=(0, 1))
        std_rgb  = img.std(axis=(0, 1))
        mean_hsv = hsv.mean(axis=(0, 1))
        std_hsv  = hsv.std(axis=(0, 1))
        lbp = local_binary_pattern(gray, 8, 1, method="uniform")
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
        lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-7)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = edges.sum() / edges.size
        return np.concatenate([
            hist_r, hist_g, hist_b, hist_h, hist_s,
            mean_rgb, std_rgb, mean_hsv, std_hsv,
            lbp_hist, [edge_density],
        ])

    def predict(img_paths):
        feats = np.array([_extract(p) for p in img_paths])
        feats = scaler.transform(feats)
        return xgb_model.predict(feats)

    return predict, "xgb"


# ---- 4i. YOLO ---------------------------------------------------------------
def build_yolo():
    from ultralytics import YOLO
    path = (
        PROJECT_ROOT / "models" / "yolo" / "yolo"
        / "apple_leaf_results_runs" / "classify"
        / "apple_leaf_classification" / "yolo_run" / "weights" / "best.pt"
    )
    model = YOLO(str(path))
    return model


# ---- 4j. CNN (Keras) --------------------------------------------------------
def build_cnn(variant):
    fname = "best_model.h5" if variant == "best" else "dense_cnn_final.h5"
    path = PROJECT_ROOT / "models" / "CNN" / fname
    model = tf.keras.models.load_model(str(path), compile=False)
    return model


# ---- 4k. AlexNet (Keras) ----------------------------------------------------
def build_alexnet(variant):
    fname = "best_alexnet.h5" if variant == "best" else "dense_alexnet_final.h5"
    path = PROJECT_ROOT / "models" / "Alexnet" / fname
    model = tf.keras.models.load_model(str(path), compile=False)
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# 5. INFERENCE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _pytorch_inference(model, dataset, batch_size=32, device=DEVICE):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    y_true, y_pred = [], []
    total_time = 0.0
    with torch.no_grad():
        for imgs, labels, _ in tqdm(loader, leave=False):
            imgs = imgs.to(device)
            t0 = time.perf_counter()
            logits = model(imgs)
            preds = logits.argmax(dim=1).cpu().numpy()
            total_time += time.perf_counter() - t0
            y_true.extend(labels.numpy())
            y_pred.extend(preds)
    avg_ms = (total_time / len(dataset)) * 1000
    return np.array(y_true), np.array(y_pred), avg_ms


def _vqe_qvit_v6_tta_inference(model, dataset, batch_size=1, device=DEVICE):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    y_true, y_pred = [], []
    total_time = 0.0
    with torch.no_grad():
        for imgs, labels, _ in tqdm(loader, leave=False):
            imgs = imgs.to(device)
            t0 = time.perf_counter()
            probs  = torch.softmax(model(imgs), dim=1)
            probs += torch.softmax(model(torch.flip(imgs, dims=[3])), dim=1)
            probs += torch.softmax(model(torch.flip(imgs, dims=[2])), dim=1)
            probs += torch.softmax(model(torch.flip(torch.flip(imgs, dims=[3]), dims=[2])), dim=1)
            probs += torch.softmax(model(torch.rot90(imgs, k=1, dims=[2, 3])), dim=1)
            probs = probs / 5.0
            preds = probs.argmax(dim=1).cpu().numpy()
            total_time += time.perf_counter() - t0
            y_true.extend(labels.numpy())
            y_pred.extend(preds)
    avg_ms = (total_time / len(dataset)) * 1000
    return np.array(y_true), np.array(y_pred), avg_ms


def _keras_inference(model, dataset, img_size=224, batch_size=32):
    y_true, y_pred = [], []
    total_time = 0.0
    paths = [str(dataset.img_files[i]) for i in range(len(dataset))]
    labels_all = []
    for i in range(len(dataset)):
        _, lbl, _ = dataset[i]
        labels_all.append(lbl)
    for start in tqdm(range(0, len(paths), batch_size), leave=False):
        bp = paths[start: start + batch_size]
        bl = labels_all[start: start + batch_size]
        imgs = []
        for p in bp:
            img = tf.keras.preprocessing.image.load_img(p, target_size=(img_size, img_size))
            arr = tf.keras.preprocessing.image.img_to_array(img) / 255.0
            imgs.append(arr)
        batch = np.array(imgs)
        t0 = time.perf_counter()
        preds = model.predict(batch, verbose=0)
        total_time += time.perf_counter() - t0
        y_pred.extend(preds.argmax(axis=1))
        y_true.extend(bl)
    avg_ms = (total_time / len(paths)) * 1000
    return np.array(y_true), np.array(y_pred), avg_ms


def _sklearn_inference(predict_fn, dataset, batch_size=32):
    y_true, y_pred = [], []
    total_time = 0.0
    paths = [str(dataset.img_files[i]) for i in range(len(dataset))]
    labels_all = []
    for i in range(len(dataset)):
        _, lbl, _ = dataset[i]
        labels_all.append(lbl)
    for start in tqdm(range(0, len(paths), batch_size), leave=False):
        bp = paths[start: start + batch_size]
        bl = labels_all[start: start + batch_size]
        t0 = time.perf_counter()
        preds = predict_fn(bp)
        total_time += time.perf_counter() - t0
        y_pred.extend(preds)
        y_true.extend(bl)
    avg_ms = (total_time / len(paths)) * 1000
    return np.array(y_true), np.array(y_pred), avg_ms


def _yolo_inference(model, dataset):
    y_true, y_pred = [], []
    total_time = 0.0
    for i in tqdm(range(len(dataset)), leave=False):
        path = str(dataset.img_files[i])
        _, lbl, _ = dataset[i]
        t0 = time.perf_counter()
        results = model(path, verbose=False)
        pred_cls = results[0].probs.top1
        total_time += time.perf_counter() - t0
        y_true.append(lbl)
        y_pred.append(pred_cls)
    avg_ms = (total_time / len(dataset)) * 1000
    return np.array(y_true), np.array(y_pred), avg_ms


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SAVE HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def _save(fig, name):
    """Save figure as both PDF (vector) and PNG (raster)."""
    fig.savefig(str(SAVE_DIR / f"{name}.pdf"), format="pdf")
    fig.savefig(str(SAVE_DIR / f"{name}.png"), format="png")
    plt.close(fig)
    print(f"  ✓ Saved {name}.pdf / .png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. PLOTTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

# ---- 7a. Master Comparison Table (image) ------------------------------------
def plot_master_table(df):
    """Render the overall metrics comparison as a styled table image."""
    cols = ['Model', 'Test Acc(%)', 'Prec(%)', 'Rec(%)', 'F1(%)',
            'Kappa', 'MCC', 'IT(ms)', 'Params(M)']
    cell_data = []
    for _, row in df.iterrows():
        cell_data.append([
            MODEL_SHORT.get(row['Model'], row['Model']),
            f"{row['test_acc']:.2f}",
            f"{row['weighted_precision']:.2f}",
            f"{row['weighted_recall']:.2f}",
            f"{row['weighted_f1']:.2f}",
            f"{row['kappa']:.4f}",
            f"{row['mcc']:.4f}",
            f"{row['inference_ms']:.1f}" if not np.isnan(row['inference_ms']) else "N/A",
            f"{row['params_m']:.2f}" if not np.isnan(row['params_m']) else "N/A",
        ])

    fig, ax = plt.subplots(figsize=(16, 0.45 * len(cell_data) + 2))
    ax.axis('off')
    ax.set_title("Model Comparison — All Metrics Overview",
                 fontsize=14, fontweight="bold", pad=20)

    table = ax.table(cellText=cell_data, colLabels=cols,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)

    # Header styling
    for j in range(len(cols)):
        cell = table[0, j]
        cell.set_facecolor('#3A0CA3')
        cell.set_text_props(color='white', fontweight='bold')

    # Find best values for highlighting
    numeric_cols_idx = {'test_acc': 1, 'weighted_precision': 2,
                        'weighted_recall': 3, 'weighted_f1': 4,
                        'kappa': 5, 'mcc': 6}
    best_idx = {}
    for col_name, col_j in numeric_cols_idx.items():
        vals = df[col_name].values
        best_idx[col_j] = np.nanargmax(vals)

    # Alternate rows + highlight best
    for i in range(1, len(cell_data) + 1):
        for j in range(len(cols)):
            cell = table[i, j]
            cell.set_facecolor('#F0EFFF' if i % 2 == 0 else '#FFFFFF')
            cell.set_edgecolor('#CCCCCC')
            # Highlight best value in green
            if j in best_idx and best_idx[j] == (i - 1):
                cell.set_facecolor('#C8F7C5')
                cell.set_text_props(fontweight='bold')

    fig.tight_layout()
    _save(fig, "comparison_master_table")


# ---- 7b. Per-class Heatmap --------------------------------------------------
def plot_perclass_heatmap(matrix, model_names_short, class_short,
                          title, filename, fmt=".1f", cmap_name="YlGnBu"):
    """Heatmap: models (rows) × classes (columns)."""
    fig, ax = plt.subplots(figsize=(13, max(5, len(model_names_short) * 0.55 + 2)))
    cmap = cmap_name
    sns.heatmap(
        matrix, annot=True, fmt=fmt, cmap=cmap,
        xticklabels=class_short, yticklabels=model_names_short, ax=ax,
        vmin=0, vmax=100, linewidths=0.5, linecolor='#E8E8E8',
        annot_kws={"fontsize": 8.5, "fontweight": "bold"},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Class", fontweight="bold")
    ax.set_ylabel("Model", fontweight="bold")
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    ax.tick_params(axis='y', rotation=0, labelsize=9)
    fig.tight_layout()
    _save(fig, filename)


# ---- 7c. Parameters & Accuracy (dual y-axis, ref panel a) -------------------
def plot_params_accuracy(df):
    """Bar chart of parameters with overlaid accuracy lines (dual y-axis)."""
    model_labels = [MODEL_SHORT.get(m, m) for m in df['Model']]
    x = np.arange(len(df))

    fig, ax1 = plt.subplots(figsize=(16, 7))

    # Bars — Parameters
    params = df['params_m'].values
    bars = ax1.bar(x, np.nan_to_num(params, nan=0), color='#B5A8D5',
                   alpha=0.7, edgecolor='#7209B7', linewidth=0.5, label='Parameters (M)')

    # Annotate bars
    for i, (xi, v) in enumerate(zip(x, params)):
        if not np.isnan(v):
            ax1.text(xi, v + 1, f"{v:.1f}", ha='center', va='bottom',
                     fontsize=7.5, fontweight='bold', color='#3A0CA3')

    ax1.set_ylabel("Parameters (Million)", fontweight="bold", color='#3A0CA3')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels, rotation=40, ha='right', fontsize=9)
    ax1.tick_params(axis='y', colors='#3A0CA3')

    # Lines — Accuracy (right y-axis)
    ax2 = ax1.twinx()
    ax2.plot(x, df['train_acc'].values, color='#F72585', lw=2.2, marker='o',
             markersize=6, label='Train Accuracy (%)', zorder=5)
    ax2.plot(x, df['test_acc'].values, color='#4361EE', lw=2.2, marker='s',
             markersize=6, label='Test Accuracy (%)', zorder=5)

    # Annotate accuracy points
    for xi, ta, va in zip(x, df['train_acc'].values, df['test_acc'].values):
        ax2.annotate(f"{ta:.1f}", (xi, ta), textcoords="offset points",
                     xytext=(0, 8), fontsize=6.5, ha='center', color='#F72585')
        ax2.annotate(f"{va:.1f}", (xi, va), textcoords="offset points",
                     xytext=(0, -12), fontsize=6.5, ha='center', color='#4361EE')

    ax2.set_ylabel("Accuracy (%)", fontweight="bold", color='#4361EE')
    ax2.tick_params(axis='y', colors='#4361EE')
    y_min = min(df['train_acc'].min(), df['test_acc'].min()) - 3
    ax2.set_ylim(max(y_min, 60), 102)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc='upper center', bbox_to_anchor=(0.5, -0.18),
               ncol=3, fontsize=9, frameon=True, framealpha=0.9)

    ax1.set_title("Parameters & Accuracy per Model",
                  fontsize=14, fontweight="bold", pad=14)
    ax1.grid(True, alpha=0.2)
    fig.tight_layout()
    _save(fig, "params_vs_accuracy")


# ---- 7d. Per-class Line Plot ------------------------------------------------
def plot_perclass_lines(perclass_data, model_order, class_short,
                        ylabel, title, filename):
    """Multi-line plot: one line per model, classes on x-axis."""
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(class_short))

    for mname in model_order:
        if mname not in perclass_data:
            continue
        vals = perclass_data[mname]
        short = MODEL_SHORT.get(mname, mname)
        ax.plot(x, vals, color=MODEL_COLORS[mname], marker=MODEL_MARKERS[mname],
                lw=1.8, markersize=7, label=short, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(class_short, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=12)
    y_min = 75
    for mname in model_order:
        if mname in perclass_data:
            y_min = min(y_min, min(perclass_data[mname]) - 3)
    ax.set_ylim(max(y_min, 50), 102)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22),
              ncol=5, fontsize=8.5, frameon=True, framealpha=0.9,
              columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout()
    _save(fig, filename)


# ---- 7e. Combined 2×2 Panel -------------------------------------------------
def plot_combined_panel(pc_prec, pc_rec, pc_f1, df, model_order, class_short):
    """
    2×2 panel:
      (a) Parameters + Accuracy dual y-axis
      (b) Per-class Precision lines
      (c) Per-class Recall lines
      (d) Per-class F1 lines
    """
    fig, axes = plt.subplots(2, 2, figsize=(22, 16))
    fig.suptitle("Multi-Model Comparison — Apple Leaf Disease Classification",
                 fontsize=16, fontweight="bold", y=0.98)

    x_cls = np.arange(len(class_short))
    model_labels = [MODEL_SHORT.get(m, m) for m in df['Model']]
    x_mod = np.arange(len(df))

    # ---- (a) Parameters & Accuracy ----
    ax1 = axes[0, 0]
    params = df['params_m'].values
    ax1.bar(x_mod, np.nan_to_num(params, nan=0), color='#B5A8D5',
            alpha=0.7, edgecolor='#7209B7', linewidth=0.5)
    for i, v in enumerate(params):
        if not np.isnan(v):
            ax1.text(i, v + 0.5, f"{v:.0f}", ha='center', fontsize=6, fontweight='bold')
    ax1.set_ylabel("Params (M)", color='#3A0CA3', fontsize=10)
    ax1.set_xticks(x_mod)
    ax1.set_xticklabels(model_labels, rotation=40, ha='right', fontsize=7.5)
    ax1.tick_params(axis='y', colors='#3A0CA3', labelsize=8)

    ax1b = ax1.twinx()
    ax1b.plot(x_mod, df['train_acc'].values, 'o-', color='#F72585', lw=1.8,
              markersize=4, label='Train Acc')
    ax1b.plot(x_mod, df['test_acc'].values, 's-', color='#4361EE', lw=1.8,
              markersize=4, label='Test Acc')
    ax1b.set_ylabel("Accuracy (%)", color='#4361EE', fontsize=10)
    ax1b.tick_params(axis='y', colors='#4361EE', labelsize=8)
    y_min_a = min(df['train_acc'].min(), df['test_acc'].min()) - 3
    ax1b.set_ylim(max(y_min_a, 60), 102)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, ['Params (M)'] + l2, fontsize=7, loc='lower right')
    ax1.set_title("(a) Parameters & Accuracy", fontweight="bold")

    # ---- panels (b), (c), (d) ----
    panel_data = [
        (axes[0, 1], pc_prec,  "Precision (%)", "(b) Per-Class Precision"),
        (axes[1, 0], pc_rec,   "Recall (%)",    "(c) Per-Class Recall"),
        (axes[1, 1], pc_f1,    "F1-Score (%)",  "(d) Per-Class F1-Score"),
    ]
    for ax, pc_dict, ylab, ttl in panel_data:
        for mname in model_order:
            if mname not in pc_dict:
                continue
            ax.plot(x_cls, pc_dict[mname], color=MODEL_COLORS[mname],
                    marker=MODEL_MARKERS[mname], lw=1.3, markersize=5,
                    label=MODEL_SHORT.get(mname, mname), alpha=0.85)
        ax.set_xticks(x_cls)
        ax.set_xticklabels(class_short, rotation=45, ha='right', fontsize=7.5)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_title(ttl, fontweight="bold")
        y_min_p = 75
        for mname in model_order:
            if mname in pc_dict:
                y_min_p = min(y_min_p, min(pc_dict[mname]) - 3)
        ax.set_ylim(max(y_min_p, 50), 102)

    # Single legend for (b,c,d) at bottom
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               bbox_to_anchor=(0.5, -0.02), ncol=7, fontsize=8,
               frameon=True, framealpha=0.9)

    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    _save(fig, "combined_panel_2x2")


# ---- 7f. F1 Bar Chart -------------------------------------------------------
def plot_f1_bar(df):
    """Grouped bar: Macro F1 vs Weighted F1 per model."""
    model_labels = [MODEL_SHORT.get(m, m) for m in df['Model']]
    x = np.arange(len(df))
    w = 0.35

    fig, ax = plt.subplots(figsize=(15, 6.5))
    bars1 = ax.bar(x - w/2, df['macro_f1'].values, w,
                   label='Macro F1', color='#4361EE', edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + w/2, df['weighted_f1'].values, w,
                   label='Weighted F1', color='#F72585', edgecolor='white', linewidth=0.5)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, rotation=40, ha='right', fontsize=9)
    ax.set_ylabel("F1-Score (%)", fontweight="bold")
    ax.set_title("F1-Score Comparison — Macro vs Weighted", fontweight="bold", pad=12)
    ax.set_ylim(0, 110)
    ax.legend(frameon=True, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "f1_comparison_bar")


# ---- 7g. Radar Chart (top N models) -----------------------------------------
def plot_radar(df, top_n=6):
    """Spider/radar chart for the top-N models by test accuracy."""
    df_top = df.nlargest(top_n, 'test_acc')
    metrics = ['test_acc', 'weighted_precision', 'weighted_recall',
               'weighted_f1', 'kappa_pct', 'mcc_pct']
    metric_labels = ['Test Acc', 'Precision', 'Recall', 'F1', 'Kappa×100', 'MCC×100']

    # Prepare data (normalize kappa & MCC to percentage scale)
    radar_data = df_top.copy()
    radar_data['kappa_pct'] = radar_data['kappa'] * 100
    radar_data['mcc_pct']   = radar_data['mcc'] * 100

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for _, row in radar_data.iterrows():
        mname = row['Model']
        values = [row[m] for m in metrics]
        values += values[:1]
        color = MODEL_COLORS.get(mname, '#333333')
        short = MODEL_SHORT.get(mname, mname)
        ax.plot(angles, values, 'o-', color=color, lw=2, markersize=5,
                label=short, alpha=0.8)
        ax.fill(angles, values, color=color, alpha=0.08)

    ax.set_thetagrids(np.degrees(angles[:-1]), metric_labels, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title(f"Radar Comparison — Top {top_n} Models",
                 fontsize=14, fontweight="bold", pad=25, y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1),
              fontsize=9, frameon=True, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "radar_comparison")


# ---- 7h. Scatter: Inference Time vs Accuracy --------------------------------
def plot_scatter(df):
    """Bubble chart: x=inference time, y=test accuracy, size=F1."""
    fig, ax = plt.subplots(figsize=(12, 8))

    sizes = df['weighted_f1'].values * 5 + 50
    sc = ax.scatter(
        df['inference_ms'].values, df['test_acc'].values,
        s=sizes, c=df['weighted_f1'].values, cmap='RdYlGn',
        edgecolors='k', alpha=0.8, linewidths=0.5, zorder=5,
    )

    for _, row in df.iterrows():
        short = MODEL_SHORT.get(row['Model'], row['Model'])
        ax.annotate(short, (row['inference_ms'], row['test_acc']),
                    fontsize=7.5, ha='center', va='bottom',
                    textcoords="offset points", xytext=(0, 10),
                    fontweight='bold')

    ax.set_xlabel("Inference Time (ms / image)", fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax.set_title("Inference Time vs Test Accuracy\n(bubble size ∝ F1-Score)",
                 fontsize=13, fontweight="bold", pad=12)
    plt.colorbar(sc, ax=ax, label="Weighted F1 (%)", shrink=0.8)
    fig.tight_layout()
    _save(fig, "time_vs_accuracy_scatter")


# ---- 7i. Metric Deltas from Best Model --------------------------------------
def plot_metric_deltas(df):
    """Bar chart showing each model's gap from the best on key metrics."""
    metrics_show = {
        'test_acc':           'Test Accuracy',
        'weighted_precision': 'Precision',
        'weighted_recall':    'Recall',
        'weighted_f1':        'F1-Score',
    }
    model_labels = [MODEL_SHORT.get(m, m) for m in df['Model']]
    x = np.arange(len(df))
    n = len(metrics_show)
    width = 0.8 / n
    colors = ['#4361EE', '#F72585', '#43AA8B', '#F8961E']

    fig, ax = plt.subplots(figsize=(16, 7))

    for i, (col, label) in enumerate(metrics_show.items()):
        best_val = df[col].max()
        deltas = df[col].values - best_val  # negative = worse than best
        offset = (i - n/2 + 0.5) * width
        ax.bar(x + offset, deltas, width, label=label, color=colors[i],
               edgecolor='white', linewidth=0.3, alpha=0.85)

    ax.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, rotation=40, ha='right', fontsize=9)
    ax.set_ylabel("Delta from Best (%)", fontweight="bold")
    ax.set_title("Performance Gap from Best Model per Metric",
                 fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc='lower left', fontsize=9, frameon=True, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "metric_deltas")


# ---- 7j. Per-Class Metrics Table (image) ------------------------------------
def plot_perclass_table(per_class_all, model_order, class_names):
    """Render a detailed per-class metrics table for all models."""
    # Build table data: each row = (Model, Class, Precision, Recall, F1, Support)
    cell_data = []
    for mname in model_order:
        if mname not in per_class_all:
            continue
        pc = per_class_all[mname]
        short = MODEL_SHORT.get(mname, mname)
        for c_idx in range(len(class_names)):
            cell_data.append([
                short,
                class_names[c_idx],
                f"{pc['precision'][c_idx]:.1f}",
                f"{pc['recall'][c_idx]:.1f}",
                f"{pc['f1'][c_idx]:.1f}",
                str(int(pc['support'][c_idx])),
            ])

    # This table is very large — save as CSV instead of image
    csv_path = SAVE_DIR / "perclass_metrics_detailed.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Class", "Precision(%)", "Recall(%)", "F1(%)", "Support"])
        for row in cell_data:
            writer.writerow(row)
    print(f"  ✓ Saved perclass_metrics_detailed.csv")


# ---- 7k. Train vs Test Accuracy Grouped Bar ---------------------------------
def plot_train_test_bar(df):
    """Simple grouped bar: Train Acc vs Test Acc per model."""
    model_labels = [MODEL_SHORT.get(m, m) for m in df['Model']]
    x = np.arange(len(df))
    w = 0.35

    fig, ax = plt.subplots(figsize=(15, 6.5))
    bars1 = ax.bar(x - w/2, df['train_acc'].values, w,
                   label='Train Accuracy', color='#4361EE', edgecolor='white')
    bars2 = ax.bar(x + w/2, df['test_acc'].values, w,
                   label='Test Accuracy', color='#F72585', edgecolor='white')

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, rotation=40, ha='right', fontsize=9)
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Train vs Test Accuracy per Model", fontweight="bold", pad=12)
    y_min = min(df['train_acc'].min(), df['test_acc'].min()) - 5
    ax.set_ylim(max(y_min, 50), 108)
    ax.legend(frameon=True, framealpha=0.9, fontsize=10)
    fig.tight_layout()
    _save(fig, "train_vs_test_accuracy")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  MULTI-MODEL COMPARISON — APPLE LEAF DISEASE CLASSIFICATION")
    print("=" * 70)

    # ---- Model registry (13 models, no v3) ----
    MODEL_REGISTRY = [
        # (display_name,        key,          mtype,        tf_val,      bs)
        ("SVM",                 "svm",        "sklearn",    None,        32),
        ("Swin Transformer",    "swin",       "pytorch",    imagenet_tf, 32),
        ("VGGNet",              "vgg",        "pytorch",    imagenet_tf, 32),
        ("ViT",                 "vit",        "pytorch",    imagenet_tf, 32),
        ("VQE+QViT (v6)",      "vqe_v6",     "pytorch",    half_tf,     16),
        ("XGBoost",             "xgb",        "sklearn",    None,        32),
        ("YOLO",                "yolo",       "yolo",       None,        1),
        ("QViT",                "qvit",       "pytorch",    half_tf,     1),
        ("QResNet",             "qresnet",    "pytorch",    imagenet_tf, 1),
        ("CNN (best)",          "cnn_best",   "keras",      None,        32),
        ("AlexNet (best)",      "alex_best",  "keras_alex", None,        32),
    ]
    MODEL_DISPLAY_ORDER = [item[0] for item in MODEL_REGISTRY]

    # ---- Evaluate all models ----
    raw_results = {}

    for display_name, key, mtype, tf_val, bs in MODEL_REGISTRY:
        print(f"\n{'─' * 60}")
        print(f"  Evaluating: {display_name}")
        print(f"{'─' * 60}")

        entry = {
            'status': 'OK',
            'train_y_true': None, 'train_y_pred': None,
            'test_y_true': None,  'test_y_pred': None,
            'inference_time_ms': np.nan,
            'params_million': np.nan,
        }

        model_ref = None

        try:
            # ---- BUILD MODEL ----
            pred_fn = None
            if key == "svm":
                pred_fn, _ = build_svm()
            elif key == "swin":
                model_ref = build_swin()
            elif key == "vgg":
                model_ref = build_vgg()
            elif key == "vit":
                model_ref = build_vit()
            elif key == "vqe_v6":
                if not PL_AVAILABLE:
                    raise ImportError("PennyLane not installed")
                model_ref = build_vqe_qvit_v6()
            elif key == "xgb":
                pred_fn, _ = build_xgboost()
            elif key == "yolo":
                model_ref = build_yolo()
            elif key == "qvit":
                if not PL_AVAILABLE:
                    raise ImportError("PennyLane not installed")
                model_ref = build_qvit()
            elif key == "qresnet":
                if not PL_AVAILABLE:
                    raise ImportError("PennyLane not installed")
                model_ref = build_qresnet()
            elif key == "cnn_best":
                model_ref = build_cnn("best")
            elif key == "cnn_final":
                model_ref = build_cnn("final")
            elif key == "alex_best":
                model_ref = build_alexnet("best")
            elif key == "alex_final":
                model_ref = build_alexnet("final")

            # ---- PARAMETER COUNT ----
            if mtype == "pytorch" and model_ref is not None and key != "yolo":
                entry['params_million'] = sum(
                    p.numel() for p in model_ref.parameters()) / 1e6
            elif mtype in ("keras", "keras_alex") and model_ref is not None:
                entry['params_million'] = model_ref.count_params() / 1e6

            # ---- INFERENCE ----
            if key == "vqe_v6":
                ds_train = get_dataset("train", transform=tf_val)
                ds_test  = get_dataset("val",  transform=tf_val)
                yt_tr, yp_tr, _ = _pytorch_inference(model_ref, ds_train, bs)
                yt_te, yp_te, it = _pytorch_inference(model_ref, ds_test, bs)

            elif mtype == "pytorch":
                ds_train = get_dataset("train", transform=tf_val)
                ds_test  = get_dataset("test",  transform=tf_val)
                yt_tr, yp_tr, _ = _pytorch_inference(model_ref, ds_train, bs)
                yt_te, yp_te, it = _pytorch_inference(model_ref, ds_test, bs)

            elif mtype == "sklearn":
                ds_train = get_dataset("train", transform=None)
                ds_test  = get_dataset("test",  transform=None)
                yt_tr, yp_tr, _ = _sklearn_inference(pred_fn, ds_train, bs)
                yt_te, yp_te, it = _sklearn_inference(pred_fn, ds_test, bs)

            elif mtype == "yolo":
                ds_train = get_dataset("train", transform=None)
                ds_test  = get_dataset("test",  transform=None)
                yt_tr, yp_tr, _ = _yolo_inference(model_ref, ds_train)
                yt_te, yp_te, it = _yolo_inference(model_ref, ds_test)

            elif mtype == "keras":
                ds_train = get_dataset("train", transform=None)
                ds_test  = get_dataset("test",  transform=None)
                yt_tr, yp_tr, _ = _keras_inference(model_ref, ds_train, 224, bs)
                yt_te, yp_te, it = _keras_inference(model_ref, ds_test, 224, bs)

            elif mtype == "keras_alex":
                ds_train = get_dataset("train", transform=None)
                ds_test  = get_dataset("test",  transform=None)
                yt_tr, yp_tr, _ = _keras_inference(model_ref, ds_train, 227, bs)
                yt_te, yp_te, it = _keras_inference(model_ref, ds_test, 227, bs)

            entry['train_y_true'] = yt_tr
            entry['train_y_pred'] = yp_tr
            entry['test_y_true']  = yt_te
            entry['test_y_pred']  = yp_te
            entry['inference_time_ms'] = it

            train_acc = accuracy_score(yt_tr, yp_tr) * 100
            test_acc  = accuracy_score(yt_te, yp_te) * 100
            wf1 = f1_score(yt_te, yp_te, average='weighted', zero_division=0) * 100
            print(f"  ✓ Train Acc: {train_acc:.2f}% | "
                  f"Test Acc: {test_acc:.2f}% | F1: {wf1:.2f}%")

        except Exception as e:
            entry['status'] = f"FAILED: {e}"
            print(f"  ✗ {entry['status']}")

        raw_results[display_name] = entry

        # ---- Free GPU memory ----
        if mtype == "pytorch" and model_ref is not None:
            try:
                del model_ref
                torch.cuda.empty_cache()
            except Exception:
                pass
        elif mtype in ("keras", "keras_alex") and model_ref is not None:
            try:
                del model_ref
                tf.keras.backend.clear_session()
            except Exception:
                pass

    # ══════════════════════════════════════════════════════════════════════════
    # COMPUTE COMPREHENSIVE METRICS
    # ══════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("  COMPUTING COMPREHENSIVE METRICS")
    print("=" * 70)

    model_order = [m for m in MODEL_DISPLAY_ORDER if m in raw_results
                   and raw_results[m]['status'] == 'OK']
    print(f"  Successfully evaluated {len(model_order)} / {len(MODEL_REGISTRY)} models")

    overall_rows = []   # for DataFrame
    per_class_all = {}  # model -> {precision:[9], recall:[9], f1:[9], support:[9]}

    for mname in model_order:
        r = raw_results[mname]
        yt = r['test_y_true']
        yp = r['test_y_pred']

        # Overall metrics
        row = {
            'Model':              mname,
            'train_acc':          accuracy_score(r['train_y_true'], r['train_y_pred']) * 100,
            'test_acc':           accuracy_score(yt, yp) * 100,
            'macro_precision':    precision_score(yt, yp, average='macro', zero_division=0) * 100,
            'weighted_precision': precision_score(yt, yp, average='weighted', zero_division=0) * 100,
            'macro_recall':       recall_score(yt, yp, average='macro', zero_division=0) * 100,
            'weighted_recall':    recall_score(yt, yp, average='weighted', zero_division=0) * 100,
            'macro_f1':           f1_score(yt, yp, average='macro', zero_division=0) * 100,
            'weighted_f1':        f1_score(yt, yp, average='weighted', zero_division=0) * 100,
            'kappa':              cohen_kappa_score(yt, yp),
            'mcc':                matthews_corrcoef(yt, yp),
            'inference_ms':       r['inference_time_ms'],
            'params_m':           r['params_million'],
        }
        overall_rows.append(row)

        # Per-class metrics
        report = classification_report(
            yt, yp, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        )
        pc = {
            'precision': [report[CLASS_NAMES[i]]['precision'] * 100 for i in range(NUM_CLASSES)],
            'recall':    [report[CLASS_NAMES[i]]['recall'] * 100    for i in range(NUM_CLASSES)],
            'f1':        [report[CLASS_NAMES[i]]['f1-score'] * 100  for i in range(NUM_CLASSES)],
            'support':   [report[CLASS_NAMES[i]]['support']         for i in range(NUM_CLASSES)],
        }
        per_class_all[mname] = pc

        print(f"  {MODEL_SHORT[mname]:12s}  Acc={row['test_acc']:.2f}%  "
              f"F1={row['weighted_f1']:.2f}%  κ={row['kappa']:.4f}  "
              f"MCC={row['mcc']:.4f}")

    df = pd.DataFrame(overall_rows)
    # Sort by test accuracy (descending) for the table
    df_sorted = df.sort_values('test_acc', ascending=False).reset_index(drop=True)
    # Keep display order for line plots
    df_display = df  # already in MODEL_DISPLAY_ORDER

    # ══════════════════════════════════════════════════════════════════════════
    # GENERATE ALL COMPARISON PLOTS
    # ══════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("  GENERATING PUBLICATION-QUALITY COMPARISON PLOTS")
    print("=" * 70)

    # ---- 1. Master comparison table ----
    print("\n[Plot 1/13] Master Comparison Table")
    plot_master_table(df_sorted)

    # ---- 2-5. Per-class heatmaps ----
    model_short_order = [MODEL_SHORT[m] for m in model_order]

    for metric_key, title_metric, fname, cmap in [
        ('precision', 'Precision', 'perclass_precision_heatmap', 'YlOrRd'),
        ('recall',    'Recall',    'perclass_recall_heatmap',    'YlGnBu'),
        ('f1',        'F1-Score',  'perclass_f1_heatmap',        'PuBuGn'),
    ]:
        print(f"[Plot] Per-Class {title_metric} Heatmap")
        matrix = np.array([per_class_all[m][metric_key] for m in model_order])
        plot_perclass_heatmap(
            matrix, model_short_order, CLASS_NAMES_SHORT,
            f"Per-Class {title_metric} (%) — Models × Classes",
            fname, fmt=".1f", cmap_name=cmap
        )

    # Per-class accuracy heatmap (from confusion matrix diagonal)
    print("[Plot] Per-Class Accuracy Heatmap")
    acc_matrix = []
    for m in model_order:
        r = raw_results[m]
        cm = confusion_matrix(r['test_y_true'], r['test_y_pred'],
                              labels=range(NUM_CLASSES))
        row_sums = cm.sum(axis=1)
        pc_acc = np.where(row_sums > 0, cm.diagonal() / row_sums * 100, 0)
        acc_matrix.append(pc_acc)
    acc_matrix = np.array(acc_matrix)
    plot_perclass_heatmap(
        acc_matrix, model_short_order, CLASS_NAMES_SHORT,
        "Per-Class Accuracy (%) — Models × Classes",
        "perclass_accuracy_heatmap", fmt=".1f", cmap_name="RdYlGn"
    )

    # ---- 6. Parameters & Accuracy (dual y-axis) ----
    print("\n[Plot 6/13] Parameters & Accuracy")
    plot_params_accuracy(df_display)

    # ---- 7. Train vs Test Accuracy ----
    print("[Plot 7/13] Train vs Test Accuracy")
    plot_train_test_bar(df_display)

    # ---- 8-10. Per-class line plots ----
    pc_prec = {m: per_class_all[m]['precision'] for m in model_order}
    pc_rec  = {m: per_class_all[m]['recall']    for m in model_order}
    pc_f1   = {m: per_class_all[m]['f1']        for m in model_order}

    print("[Plot 8/13] Per-Class Precision Lines")
    plot_perclass_lines(pc_prec, model_order, CLASS_NAMES_SHORT,
                        "Precision (%)",
                        "Per-Class Precision — All Models",
                        "precision_per_class")

    print("[Plot 9/13] Per-Class Recall Lines")
    plot_perclass_lines(pc_rec, model_order, CLASS_NAMES_SHORT,
                        "Recall (%)",
                        "Per-Class Recall — All Models",
                        "recall_per_class")

    print("[Plot 10/13] Per-Class F1 Lines")
    plot_perclass_lines(pc_f1, model_order, CLASS_NAMES_SHORT,
                        "F1-Score (%)",
                        "Per-Class F1-Score — All Models",
                        "f1_per_class")

    # ---- 11. Combined 2×2 panel ----
    print("[Plot 11/13] Combined 2×2 Panel")
    plot_combined_panel(pc_prec, pc_rec, pc_f1, df_display,
                        model_order, CLASS_NAMES_SHORT)

    # ---- 12. F1 bar chart ----
    print("[Plot 12/13] F1 Comparison Bar")
    plot_f1_bar(df_display)

    # ---- 13. Radar chart ----
    print("[Plot 13/13] Radar Chart")
    plot_radar(df_display, top_n=min(6, len(df_display)))

    # ---- 14. Scatter: time vs accuracy ----
    print("[Plot 14] Inference Time vs Accuracy Scatter")
    plot_scatter(df_display)

    # ---- 15. Metric deltas ----
    print("[Plot 15] Metric Deltas from Best")
    plot_metric_deltas(df_display)

    # ---- 16. Per-class detailed table (CSV) ----
    print("[Plot 16] Per-Class Detailed Table (CSV)")
    plot_perclass_table(per_class_all, model_order, CLASS_NAMES)

    # ══════════════════════════════════════════════════════════════════════════
    # SAVE RESULTS
    # ══════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("  SAVING RESULTS")
    print("=" * 70)

    # ---- CSV ----
    csv_path = SAVE_DIR / "comparison_table.csv"
    df_sorted.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"  ✓ Saved comparison_table.csv")

    # ---- JSON ----
    json_out = {}
    for mname in model_order:
        r = raw_results[mname]
        row = [row for row in overall_rows if row['Model'] == mname][0]
        json_out[mname] = {
            'overall': {
                k: (float(v) if isinstance(v, (float, np.floating)) else v)
                for k, v in row.items() if k != 'Model'
            },
            'per_class': {
                CLASS_NAMES[i]: {
                    'precision': per_class_all[mname]['precision'][i],
                    'recall':    per_class_all[mname]['recall'][i],
                    'f1':        per_class_all[mname]['f1'][i],
                    'support':   int(per_class_all[mname]['support'][i]),
                }
                for i in range(NUM_CLASSES)
            }
        }

    json_path = SAVE_DIR / "comparison_results.json"
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2, default=str)
    print(f"  ✓ Saved comparison_results.json")

    # ---- Classification reports (text) ----
    report_path = SAVE_DIR / "classification_reports.txt"
    with open(report_path, 'w') as f:
        for mname in model_order:
            r = raw_results[mname]
            f.write("=" * 70 + "\n")
            f.write(f"  {mname}\n")
            f.write("=" * 70 + "\n\n")
            report = classification_report(
                r['test_y_true'], r['test_y_pred'],
                target_names=CLASS_NAMES, digits=4
            )
            f.write(report + "\n\n")
    print(f"  ✓ Saved classification_reports.txt")

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("  ALL DONE — FILES SAVED TO:")
    print(f"  {SAVE_DIR}")
    print("=" * 70)
    print(f"""
  Generated files:
    ├── comparison_master_table.pdf / .png
    ├── perclass_accuracy_heatmap.pdf / .png
    ├── perclass_precision_heatmap.pdf / .png
    ├── perclass_recall_heatmap.pdf / .png
    ├── perclass_f1_heatmap.pdf / .png
    ├── params_vs_accuracy.pdf / .png
    ├── train_vs_test_accuracy.pdf / .png
    ├── precision_per_class.pdf / .png
    ├── recall_per_class.pdf / .png
    ├── f1_per_class.pdf / .png
    ├── combined_panel_2x2.pdf / .png
    ├── f1_comparison_bar.pdf / .png
    ├── radar_comparison.pdf / .png
    ├── time_vs_accuracy_scatter.pdf / .png
    ├── metric_deltas.pdf / .png
    ├── perclass_metrics_detailed.csv
    ├── comparison_table.csv
    ├── comparison_results.json
    └── classification_reports.txt
    """)

    # Print top-3 models
    print("  🏆 Top-3 Models by Test Accuracy:")
    for i, row in df_sorted.head(3).iterrows():
        print(f"    {i+1}. {row['Model']:25s}  "
              f"Acc={row['test_acc']:.2f}%  F1={row['weighted_f1']:.2f}%  "
              f"κ={row['kappa']:.4f}")
    print()
