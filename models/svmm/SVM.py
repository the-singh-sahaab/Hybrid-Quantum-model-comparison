import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from PIL import Image, ImageEnhance
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import seaborn as sns
import joblib
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# 1. SETUP DATASET PATH
base_path = Path('/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf')
yaml_path = base_path / 'data.yaml'

print(f"? Using path: {base_path}")

if not yaml_path.exists():
    print(f"Error: data.yaml not found at {yaml_path}")
    exit(1)

with open(yaml_path, 'r') as f:
    config = yaml.safe_load(f)

print(f"Classes: {config['nc']}, Names: {config['names']}")

# Check GPU
gpus = tf.config.list_physical_devices('GPU')
print(f"\nGPU Available: {len(gpus)} GPU(s)")
if gpus:
    print(f"Using GPU for feature extraction")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# Load feature extractor
print("\nLoading EfficientNetB0...")
feature_model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')
feature_model.trainable = False

# 2. LOAD DATA WITH AUGMENTATION
def augment_image(img):
    """Apply random augmentations"""
    augmented = [img]
    
    # Horizontal flip
    augmented.append(img.transpose(Image.FLIP_LEFT_RIGHT))
    
    # Vertical flip
    augmented.append(img.transpose(Image.FLIP_TOP_BOTTOM))
    
    # Rotate
    augmented.append(img.rotate(15))
    augmented.append(img.rotate(-15))
    
    # Brightness
    enhancer = ImageEnhance.Brightness(img)
    augmented.append(enhancer.enhance(1.2))
    augmented.append(enhancer.enhance(0.8))
    
    # Contrast
    enhancer = ImageEnhance.Contrast(img)
    augmented.append(enhancer.enhance(1.2))
    
    return augmented

def load_data(base_path, split, augment=False):
    img_path = config[split].replace('../', '')
    img_dir = base_path / img_path
    lbl_dir = img_dir.parent / 'labels'
    
    print(f"\nLoading {split} from {img_dir}")
    
    images, labels = [], []
    img_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
    
    for img_file in img_files:
        lbl_file = lbl_dir / f"{img_file.stem}.txt"
        if lbl_file.exists():
            with open(lbl_file, 'r') as f:
                class_id = int(f.readline().split()[0])
            
            img = Image.open(img_file).convert('RGB').resize((224, 224))
            
            if augment and split == 'train':
                aug_imgs = augment_image(img)
                for aug_img in aug_imgs:
                    images.append(np.array(aug_img))
                    labels.append(class_id)
            else:
                images.append(np.array(img))
                labels.append(class_id)
    
    print(f"? Loaded {len(images)} images")
    return np.array(images), np.array(labels)

# Load data
train_imgs, train_lbls = load_data(base_path, 'train', augment=True)
val_imgs, val_lbls = load_data(base_path, 'val', augment=False)
test_imgs, test_lbls = load_data(base_path, 'test', augment=False)

print(f"\nShapes - Train: {train_imgs.shape}, Val: {val_imgs.shape}, Test: {test_imgs.shape}")

# 3. EXTRACT FEATURES
def extract_features(images, batch_size=32):
    images = preprocess_input(images.astype(np.float32))
    features = feature_model.predict(images, batch_size=batch_size, verbose=0)
    return features

print(f"\n{'='*60}")
print("EXTRACTING CNN FEATURES")
print(f"{'='*60}")

train_feat = extract_features(train_imgs)
val_feat = extract_features(val_imgs)
test_feat = extract_features(test_imgs)

print(f"Feature shapes - Train: {train_feat.shape}, Val: {val_feat.shape}, Test: {test_feat.shape}")

# PCA
print("\nApplying PCA...")
pca = PCA(n_components=0.95, random_state=42)
train_pca = pca.fit_transform(train_feat)
val_pca = pca.transform(val_feat)
test_pca = pca.transform(test_feat)
print(f"Reduced to {train_pca.shape[1]} components")

# Scale
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_pca)
val_scaled = scaler.transform(val_pca)
test_scaled = scaler.transform(test_pca)

# 4. TRAIN SVM
print(f"\n{'='*60}")
print("TRAINING SVM")
print(f"{'='*60}")

from sklearn.model_selection import GridSearchCV

param_grid = {'C': [1, 10, 100], 'gamma': ['scale', 0.001, 0.01]}

grid = GridSearchCV(SVC(kernel='rbf', probability=True, cache_size=1000), 
                    param_grid, cv=3, n_jobs=-1, verbose=1)
grid.fit(train_scaled, train_lbls)

print(f"\nBest params: {grid.best_params_}")
print(f"Best CV score: {grid.best_score_:.4f}")

svm = grid.best_estimator_
val_acc = accuracy_score(val_lbls, svm.predict(val_scaled))
print(f"Validation Accuracy: {val_acc:.4f}")

# Train on train+val
X_all = np.vstack([train_scaled, val_scaled])
y_all = np.hstack([train_lbls, val_lbls])

final_svm = SVC(C=grid.best_params_['C'], gamma=grid.best_params_['gamma'],
                kernel='rbf', probability=True, cache_size=1000)
final_svm.fit(X_all, y_all)

# Save
joblib.dump(final_svm, 'svm_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(pca, 'pca.pkl')
print("\n? Models saved")

# 5. EVALUATE
print(f"\n{'='*60}")
print("TEST EVALUATION")
print(f"{'='*60}")

y_pred = final_svm.predict(test_scaled)
y_proba = final_svm.predict_proba(test_scaled)
test_acc = accuracy_score(test_lbls, y_pred)
conf = np.max(y_proba, axis=1)

print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Avg Confidence: {np.mean(conf):.4f}")

print(f"\n{'='*60}")
print("CLASSIFICATION REPORT")
print(f"{'='*60}")
print(classification_report(test_lbls, y_pred, target_names=config['names']))

cm = confusion_matrix(test_lbls, y_pred)
class_acc = cm.diagonal() / cm.sum(axis=1)

print(f"\nPER-CLASS ACCURACY:")
for i, name in enumerate(config['names']):
    print(f"Class {name}: {class_acc[i]:.4f} ({cm[i,i]}/{cm.sum(axis=1)[i]})")

# 6. VISUALIZATIONS
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=config['names'], yticklabels=config['names'],
            ax=axes[0,0], cbar_kws={'label': 'Count'})
axes[0,0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
axes[0,0].set_xlabel('Predicted')
axes[0,0].set_ylabel('Actual')

# Per-class accuracy
axes[0,1].barh(config['names'], class_acc, color='steelblue')
axes[0,1].set_xlabel('Accuracy')
axes[0,1].set_title('Per-Class Accuracy', fontsize=14, fontweight='bold')
axes[0,1].set_xlim([0, 1])
axes[0,1].grid(True, alpha=0.3, axis='x')

# Confidence distribution
axes[1,0].hist(conf, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
axes[1,0].axvline(np.mean(conf), color='red', linestyle='--', 
                  label=f'Mean: {np.mean(conf):.3f}')
axes[1,0].set_xlabel('Confidence')
axes[1,0].set_ylabel('Frequency')
axes[1,0].set_title('Prediction Confidence', fontsize=14, fontweight='bold')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# PCA variance
axes[1,1].plot(np.cumsum(pca.explained_variance_ratio_), linewidth=2, color='green')
axes[1,1].axhline(0.95, color='r', linestyle='--', label='95% threshold')
axes[1,1].set_xlabel('Components')
axes[1,1].set_ylabel('Cumulative Variance')
axes[1,1].set_title('PCA Explained Variance', fontsize=14, fontweight='bold')
axes[1,1].grid(True, alpha=0.3)
axes[1,1].legend()

plt.tight_layout()
plt.savefig('svm_results.png', dpi=300, bbox_inches='tight')
print("\n? Saved: 'svm_results.png'")
plt.show()

# Summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"Feature Extractor: EfficientNetB0")
print(f"Original Features: 1280")
print(f"PCA Components: {train_pca.shape[1]}")
print(f"Training Samples (augmented): {len(train_scaled)}")
print(f"Best C: {grid.best_params_['C']}")
print(f"Best Gamma: {grid.best_params_['gamma']}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"\n? Complete!")