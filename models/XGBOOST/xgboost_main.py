"""
XGBoost Classification for Apple Leaf Disease Detection
Clean version without Unicode characters
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import zipfile
import yaml

import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, f1_score)

# ============================================================================
# 1. CHECK GPU AVAILABILITY
# ============================================================================
print("="*60)
print("GPU CHECK")
print("="*60)
import subprocess
try:
    gpu_info = subprocess.check_output(['nvidia-smi']).decode('utf-8')
    print("GPU Available")
    print(gpu_info)
    GPU_AVAILABLE = True
except:
    print("No GPU detected - using CPU")
    GPU_AVAILABLE = False
print("="*60)


# ============================================================================
# 2. FEATURE EXTRACTION (NO AUGMENTATION)
# ============================================================================
def extract_features(img_path, img_size=(128, 128)):
    """
    Clean feature extraction WITHOUT augmentation
    Focus on robust, discriminative features
    """
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")
    
    img = cv2.resize(img, img_size)
    
    # Color spaces
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Feature 1: Normalized color histograms
    hist_r = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
    hist_b = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    
    # Normalize histograms
    hist_r = hist_r / (hist_r.sum() + 1e-7)
    hist_g = hist_g / (hist_g.sum() + 1e-7)
    hist_b = hist_b / (hist_b.sum() + 1e-7)
    hist_h = hist_h / (hist_h.sum() + 1e-7)
    hist_s = hist_s / (hist_s.sum() + 1e-7)
    
    # Feature 2: Color statistics
    mean_rgb = img.mean(axis=(0, 1))
    std_rgb = img.std(axis=(0, 1))
    mean_hsv = hsv.mean(axis=(0, 1))
    std_hsv = hsv.std(axis=(0, 1))
    
    # Feature 3: Texture via LBP
    from skimage.feature import local_binary_pattern
    lbp = local_binary_pattern(gray, 8, 1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-7)
    
    # Feature 4: Edge features
    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.sum() / edges.size
    
    # Combine features (total: 80 + 6 + 6 + 10 + 1 = 103 features)
    features = np.concatenate([
        hist_r, hist_g, hist_b, hist_h, hist_s,  # 80 features
        mean_rgb, std_rgb,                        # 6 features
        mean_hsv, std_hsv,                        # 6 features
        lbp_hist,                                 # 10 features
        [edge_density]                            # 1 feature
    ])
    
    return features


def load_data(data_dir, split):
    """Load images and labels from YOLO format dataset"""
    base = Path(data_dir) / split

    # Auto-detect folder names (images vs image, labels vs label)
    img_dir   = base / 'images' if (base / 'images').exists() else base / 'image'
    label_dir = base / 'labels' if (base / 'labels').exists() else base / 'label'

    print(f"  img_dir   : {img_dir}   exists={img_dir.exists()}")
    print(f"  label_dir : {label_dir} exists={label_dir.exists()}")

    X, y = [], []
    img_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
    print(f"  Found {len(img_files)} images in '{split}'")

    for img_path in tqdm(img_files, desc=f'Loading {split}'):
        try:
            label_path = label_dir / (img_path.stem + '.txt')
            if not label_path.exists():
                continue
            with open(label_path, 'r') as f:
                line = f.readline().strip()
                if not line:
                    continue
                label = int(line.split()[0])

            features = extract_features(img_path)
            X.append(features)
            y.append(label)
        except Exception as e:
            print(f"  Error [{img_path.name}]: {e}")
            continue

    return np.array(X), np.array(y)


# ============================================================================
# 3. LOAD DATASETS
# ============================================================================
# Set your dataset path here
dataset_path = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appledata/"

print("\n" + "="*60)
print("LOADING DATASETS")
print("="*60)

X_train, y_train = load_data(dataset_path, 'train')
X_val, y_val = load_data(dataset_path, 'valid')
X_test, y_test = load_data(dataset_path, 'test')

print(f"\nTrain: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")


# ============================================================================
# 4. DATA PREPROCESSING
# ============================================================================
print("\n" + "="*60)
print("PREPROCESSING DATA")
print("="*60)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"Features scaled successfully")
print(f"Feature shape: {X_train_scaled.shape[1]} dimensions")


# ============================================================================
# 5. TRAIN XGBOOST MODEL
# ============================================================================
print("\n" + "="*60)
print("TRAINING XGBOOST MODEL")
print("="*60)

# XGBoost parameters - AGGRESSIVE anti-overfitting configuration
params = {
    'objective': 'multi:softprob',
    'num_class': 9,
#    'eval_metric': 'mlogloss',

    'max_depth': 3,
    'min_child_weight': 10,
    'gamma': 0.5,

    'learning_rate': 0.05,
    'n_estimators': 500,

    'subsample': 0.7,
    'colsample_bytree': 0.6,
    'colsample_bylevel': 0.6,
    'colsample_bynode': 0.6,

    'reg_alpha': 1.0,
    'reg_lambda': 1.0,

    'tree_method': 'hist',
    'random_state': 42,
    'n_jobs': -1
}

print(f"Training with: {'GPU (cuda:0)' if GPU_AVAILABLE else 'CPU'}")
print(f"Parameters: {params}")

# Create model with early stopping
model = xgb.XGBClassifier(
    **params,
    eval_metric=['merror', 'mlogloss'],
    early_stopping_rounds=100
)

# Train with evaluation set
eval_set = [(X_train_scaled, y_train), (X_val_scaled, y_val)]
model.fit(
    X_train_scaled, y_train,
    eval_set=eval_set,
    verbose=50
)

print(f"\nTraining complete!")
print(f"Best iteration: {model.best_iteration}")
print(f"Best score: {model.best_score:.4f}")


# ============================================================================
# 6. EVALUATION AND RESULTS
# ============================================================================
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Predictions
y_train_pred = model.predict(X_train_scaled)
y_val_pred = model.predict(X_val_scaled)
y_test_pred = model.predict(X_test_scaled)

# Accuracy scores
train_acc = accuracy_score(y_train, y_train_pred)
val_acc = accuracy_score(y_val, y_val_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\nTrain Accuracy: {train_acc*100:.2f}%")
print(f"Validation Accuracy: {val_acc*100:.2f}%")
print(f"Test Accuracy: {test_acc*100:.2f}%")

# F1 scores
train_f1 = f1_score(y_train, y_train_pred, average='weighted')
val_f1 = f1_score(y_val, y_val_pred, average='weighted')
test_f1 = f1_score(y_test, y_test_pred, average='weighted')

print(f"\nTrain F1: {train_f1:.4f}")
print(f"Validation F1: {val_f1:.4f}")
print(f"Test F1: {test_f1:.4f}")


# ============================================================================
# 7. VISUALIZATION
# ============================================================================

# 7.1 Training History
results = model.evals_result()
epochs = len(results['validation_0']['merror'])
x_axis = range(0, epochs)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Error plot
ax1.plot(x_axis, results['validation_0']['merror'], label='Train')
ax1.plot(x_axis, results['validation_1']['merror'], label='Validation')
ax1.legend()
ax1.set_ylabel('Classification Error')
ax1.set_xlabel('Epoch')
ax1.set_title('XGBoost Classification Error')
ax1.grid(True, alpha=0.3)

# Loss plot
ax2.plot(x_axis, results['validation_0']['mlogloss'], label='Train')
ax2.plot(x_axis, results['validation_1']['mlogloss'], label='Validation')
ax2.legend()
ax2.set_ylabel('Log Loss')
ax2.set_xlabel('Epoch')
ax2.set_title('XGBoost Log Loss')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: training_history.png")


# 7.2 Confusion Matrix
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
class_names = ['0', '1', '2', '3', '4', '5', '6', '7', '8']

for idx, (y_true, y_pred, title) in enumerate([
    (y_train, y_train_pred, 'Train'),
    (y_val, y_val_pred, 'Validation'),
    (y_test, y_test_pred, 'Test')
]):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[idx], cbar_kws={'label': 'Count'})
    axes[idx].set_title(f'{title} Confusion Matrix', fontsize=14, fontweight='bold')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: confusion_matrices.png")


# 7.3 Feature Importance
feature_importance = model.feature_importances_
sorted_idx = np.argsort(feature_importance)[-20:]

plt.figure(figsize=(10, 8))
plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx], color='steelblue')
plt.yticks(range(len(sorted_idx)), [f'Feature {i}' for i in sorted_idx])
plt.xlabel('Importance Score', fontsize=12)
plt.title('Top 20 Feature Importances', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: feature_importance.png")


# 7.4 Per-Class Accuracy
cm_test = confusion_matrix(y_test, y_test_pred)
class_acc = cm_test.diagonal() / cm_test.sum(axis=1)

plt.figure(figsize=(10, 6))
bars = plt.bar(class_names, class_acc * 100, color='teal', alpha=0.7, edgecolor='black')
plt.xlabel('Class', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Per-Class Test Accuracy', fontsize=14, fontweight='bold')
plt.ylim(0, 105)
plt.grid(True, alpha=0.3, axis='y')

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}%', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('per_class_accuracy.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: per_class_accuracy.png")


# ============================================================================
# 8. DETAILED CLASSIFICATION REPORT
# ============================================================================
print("\n" + "="*60)
print("DETAILED TEST SET CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_test, y_test_pred, target_names=class_names, digits=4))


# ============================================================================
# 9. SAVE MODEL
# ============================================================================
import pickle

# Save model as .pkl (pickle)
with open('apple_leaf_xgboost_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model saved to 'apple_leaf_xgboost_model.pkl'")

# Save scaler as .pkl
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler saved to 'scaler.pkl'")


# ============================================================================
# 10. SUMMARY
# ============================================================================
print("\n" + "="*60)
print("TRAINING SUMMARY")
print("="*60)
print(f"GPU Used: {'Yes (cuda:0)' if GPU_AVAILABLE else 'No (CPU only)'}")
print(f"Total Training Samples: {len(X_train)}")
print(f"Total Validation Samples: {len(X_val)}")
print(f"Total Test Samples: {len(X_test)}")
print(f"Feature Dimensions: {X_train_scaled.shape[1]}")
print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")
print(f"Final Test F1 Score: {test_f1:.4f}")
print("="*60)