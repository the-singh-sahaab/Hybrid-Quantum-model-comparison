# Dense Naive Bayes for Apple Leaf Classification
# Optimized for Google Colab with GPU support

import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import cv2
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import yaml
import warnings
warnings.filterwarnings('ignore')

# Check GPU availability
import tensorflow as tf
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
print(f"TensorFlow version: {tf.__version__}\n")

# ==================== 1. UNZIP DATASET ====================
zip_path = '/content/apple-leaf.zip'  # Update this path
extract_path = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/"
if os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print(f"? Dataset extracted to {extract_path}\n")

# Find data.yaml
yaml_files = list(Path(extract_path).rglob('data.yaml'))
yaml_path = yaml_files[0] if yaml_files else Path(extract_path) / 'data.yaml'

with open(yaml_path, 'r') as f:
    config = yaml.safe_load(f)

base_dir = yaml_path.parent
print(f"Classes: {config['nc']}, Names: {config['names']}\n")

# ==================== 2. LOAD & EXTRACT FEATURES ====================
def extract_dense_features(img_path, size=(224, 224)):
    """Extract comprehensive dense features for complex model"""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    
    img = cv2.resize(img, size)
    
    # 1. Multi-scale color features
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    # Color histograms with higher bins
    hist_h = cv2.calcHist([hsv], [0], None, [64], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [64], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [64], [0, 256]).flatten()
    hist_l = cv2.calcHist([lab], [0], None, [64], [0, 256]).flatten()
    hist_a = cv2.calcHist([lab], [1], None, [64], [0, 256]).flatten()
    hist_b = cv2.calcHist([lab], [2], None, [64], [0, 256]).flatten()
    
    # RGB histograms
    hist_r = cv2.calcHist([img], [0], None, [64], [0, 256]).flatten()
    hist_g = cv2.calcHist([img], [1], None, [64], [0, 256]).flatten()
    hist_b_rgb = cv2.calcHist([img], [2], None, [64], [0, 256]).flatten()
    
    # 2. Enhanced texture features
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Multi-scale HOG
    hog1 = cv2.HOGDescriptor((224, 224), (32, 32), (16, 16), (16, 16), 9)
    hog_feat1 = hog1.compute(gray).flatten()
    
    # LBP-like features (Local Binary Pattern approximation)
    kernel_sizes = [3, 5, 7]
    texture_feats = []
    for k in kernel_sizes:
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
        texture_feats.append(blurred.flatten()[::100])  # Subsample
    texture_feats = np.concatenate(texture_feats)
    
    # 3. Edge features
    edges = cv2.Canny(gray, 100, 200)
    edge_hist = np.histogram(edges, bins=32)[0]
    
    # 4. Statistical features (multi-channel)
    channels = cv2.split(img)
    stat_feats = []
    for ch in channels:
        stat_feats.extend([
            ch.mean(), ch.std(), ch.min(), ch.max(),
            np.median(ch), np.percentile(ch, 25), np.percentile(ch, 75)
        ])
    
    # HSV statistics
    for ch in cv2.split(hsv):
        stat_feats.extend([ch.mean(), ch.std()])
    
    # 5. Spatial features (divided into regions)
    h, w = gray.shape
    regions = [
        gray[0:h//2, 0:w//2],      # Top-left
        gray[0:h//2, w//2:w],       # Top-right
        gray[h//2:h, 0:w//2],       # Bottom-left
        gray[h//2:h, w//2:w]        # Bottom-right
    ]
    spatial_feats = [r.mean() for r in regions] + [r.std() for r in regions]
    
    # Combine all features
    features = np.concatenate([
        hist_h, hist_s, hist_v, hist_l, hist_a, hist_b,
        hist_r, hist_g, hist_b_rgb,
        hog_feat1, texture_feats, edge_hist,
        stat_feats, spatial_feats
    ])
    
    return features

def load_dataset(split):
    """Load images and labels from YOLO format"""
    # Handle different split names
    yaml_key = split
    if split == 'val':
        # Try both 'val' and 'valid' from yaml
        if 'val' in config:
            yaml_key = 'val'
        elif 'valid' in config:
            yaml_key = 'valid'
    
    img_path = config.get(yaml_key, '')
    if not img_path:
        print(f"Warning: {split} path not found in YAML!")
        return np.array([]).reshape(0, 1), np.array([])  # Will be reshaped later
    
    img_path = img_path.replace('../', '')
    img_dir = base_dir / img_path
    
    # Construct label directory by replacing 'images' with 'labels' in the full path
    label_dir = img_dir.parent / 'labels'
    
    print(f"Loading {split} set from: {img_dir}")
    print(f"Labels from: {label_dir}")
    
    if not img_dir.exists():
        print(f"Warning: Directory does not exist: {img_dir}")
        return np.array([]).reshape(0, 1), np.array([])
    
    X, y = [], []
    image_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
    
    print(f"Found {len(image_files)} images in {split}")
    
    for img_file in tqdm(image_files):
        label_file = label_dir / f"{img_file.stem}.txt"
        if label_file.exists():
            features = extract_dense_features(img_file)
            if features is not None:
                with open(label_file, 'r') as f:
                    label = int(f.readline().split()[0])
                X.append(features)
                y.append(label)
    
    if len(X) == 0:
        print(f"Warning: No valid samples found in {split}")
        return np.array([]).reshape(0, 1), np.array([])
    
    return np.array(X), np.array(y)

# Load all splits
X_train, y_train = load_dataset('train')
X_val, y_val = load_dataset('val')
X_test, y_test = load_dataset('test')

print(f"\nDataset loaded:")
print(f"  Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"  Val: {X_val.shape[0]} samples")
print(f"  Test: {X_test.shape[0]} samples\n")

# ==================== 3. NORMALIZE DATA ====================
# Handle empty datasets
if len(X_val) == 0 or len(X_test) == 0:
    print("\n? Warning: Validation or Test set is empty!")
    print("Creating train/val/test split from training data...")
    
    from sklearn.model_selection import train_test_split
    
    # Split training data: 70% train, 15% val, 15% test
    X_train_new, X_temp, y_train_new, y_temp = train_test_split(
        X_train, y_train, test_size=0.3, random_state=42, stratify=y_train
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    X_train = X_train_new
    y_train = y_train_new
    
    print(f"Split created:")
    print(f"  Train: {len(y_train)} samples")
    print(f"  Val: {len(y_val)} samples")
    print(f"  Test: {len(y_test)} samples\n")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("? Data normalized\n")

# ==================== 4. TRAIN COMPLEX NAIVE BAYES MODEL ====================
print("="*60)
print("TRAINING ENHANCED GAUSSIAN NAIVE BAYES")
print("="*60)

model = GaussianNB(var_smoothing=1e-8)  # Lower smoothing for more complex decision boundaries
model.fit(X_train_scaled, y_train)

# Training accuracy
train_pred = model.predict(X_train_scaled)
train_acc = accuracy_score(y_train, train_pred)
print(f"Training Accuracy: {train_acc:.4f}")

# Validation accuracy
val_pred = model.predict(X_val_scaled)
val_acc = accuracy_score(y_val, val_pred)
print(f"Validation Accuracy: {val_acc:.4f}\n")

# Save the model
import pickle
model_data = {
    'model': model,
    'scaler': scaler,
    'config': config,
    'feature_dim': X_train.shape[1],
    'class_names': config['names']
}

with open('dense_naive_bayes_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("? Model saved as 'dense_naive_bayes_model.pkl'\n")

# ==================== 5. EVALUATE & VISUALIZE ====================

# Test predictions
test_pred = model.predict(X_test_scaled)
test_probs = model.predict_proba(X_test_scaled)

# Metrics
test_acc = accuracy_score(y_test, test_pred)
cm = confusion_matrix(y_test, test_pred)

print("="*60)
print("TEST SET RESULTS")
print("="*60)
print(f"Test Accuracy: {test_acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, test_pred, target_names=config['names']))

# ==================== VISUALIZATIONS ====================

# Create comprehensive visualization
fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(4, 4, hspace=0.35, wspace=0.35)

# 1. Confusion Matrix (larger)
ax1 = fig.add_subplot(gs[0:2, 0:2])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=config['names'], yticklabels=config['names'],
            cbar_kws={'label': 'Count'}, ax=ax1, linewidths=0.5)
ax1.set_xlabel('Predicted', fontsize=12, fontweight='bold')
ax1.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

# 2. Training vs Validation Accuracy Comparison
ax2 = fig.add_subplot(gs[0, 2])
accuracies = [train_acc, val_acc, test_acc]
labels = ['Train', 'Val', 'Test']
colors_acc = ['#2ecc71', '#3498db', '#e74c3c']
bars = ax2.bar(labels, accuracies, color=colors_acc, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Accuracy', fontweight='bold')
ax2.set_title('Accuracy Comparison', fontweight='bold')
ax2.set_ylim([0, 1])
ax2.grid(axis='y', alpha=0.3)
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{accuracies[i]:.3f}', ha='center', va='bottom', fontweight='bold')

# 3. Per-class Precision, Recall, F1
ax3 = fig.add_subplot(gs[1, 2])
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, _ = precision_recall_fscore_support(y_test, test_pred, average=None)
x_classes = np.arange(len(config['names']))
width = 0.25
ax3.bar(x_classes - width, precision, width, label='Precision', color='skyblue')
ax3.bar(x_classes, recall, width, label='Recall', color='lightcoral')
ax3.bar(x_classes + width, f1, width, label='F1-Score', color='lightgreen')
ax3.set_xlabel('Class', fontweight='bold')
ax3.set_ylabel('Score', fontweight='bold')
ax3.set_title('Per-Class Metrics', fontweight='bold')
ax3.set_xticks(x_classes)
ax3.set_xticklabels(config['names'])
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# 4. Per-class accuracy
ax4 = fig.add_subplot(gs[0, 3])
class_acc = cm.diagonal() / cm.sum(axis=1)
colors = sns.color_palette('husl', len(config['names']))
bars = ax4.barh(config['names'], class_acc, color=colors, edgecolor='black')
ax4.set_xlabel('Accuracy', fontweight='bold')
ax4.set_title('Per-Class Accuracy', fontweight='bold')
ax4.set_xlim([0, 1])
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax4.text(width, bar.get_y() + bar.get_height()/2, 
            f'{class_acc[i]:.3f}', ha='left', va='center', fontweight='bold', fontsize=8)

# 5. Prediction confidence distribution
ax5 = fig.add_subplot(gs[1, 3])
max_probs = test_probs.max(axis=1)
correct_probs = max_probs[test_pred == y_test]
incorrect_probs = max_probs[test_pred != y_test]
ax5.hist(correct_probs, bins=30, alpha=0.7, label='Correct', color='green', edgecolor='black')
ax5.hist(incorrect_probs, bins=30, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
ax5.axvline(max_probs.mean(), color='blue', linestyle='--', linewidth=2,
           label=f'Mean: {max_probs.mean():.3f}')
ax5.set_xlabel('Confidence', fontweight='bold')
ax5.set_ylabel('Frequency', fontweight='bold')
ax5.set_title('Prediction Confidence Distribution', fontweight='bold')
ax5.legend()

# 6. Class distribution comparison
ax6 = fig.add_subplot(gs[2, 0])
train_dist = np.bincount(y_train, minlength=config['nc'])
val_dist = np.bincount(y_val, minlength=config['nc'])
test_dist = np.bincount(y_test, minlength=config['nc'])
x = np.arange(len(config['names']))
width = 0.25
ax6.bar(x - width, train_dist, width, label='Train', color='#ff9999')
ax6.bar(x, val_dist, width, label='Val', color='#66b3ff')
ax6.bar(x + width, test_dist, width, label='Test', color='#99ff99')
ax6.set_xlabel('Class', fontweight='bold')
ax6.set_ylabel('Count', fontweight='bold')
ax6.set_title('Dataset Distribution', fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels(config['names'])
ax6.legend()
ax6.grid(axis='y', alpha=0.3)

# 7. Correct vs Incorrect predictions
ax7 = fig.add_subplot(gs[2, 1])
correct = (test_pred == y_test).sum()
incorrect = len(y_test) - correct
explode = (0.1, 0)
ax7.pie([correct, incorrect], labels=['Correct', 'Incorrect'], 
       autopct='%1.1f%%', colors=['#90EE90', '#FFB6C1'], startangle=90,
       explode=explode, shadow=True)
ax7.set_title(f'Test Set Predictions\nAccuracy: {test_acc:.2%}', fontweight='bold')

# 8. Class-wise correct/incorrect
ax8 = fig.add_subplot(gs[2, 2:4])
class_correct = []
class_incorrect = []
for i in range(config['nc']):
    mask = y_test == i
    class_correct.append(((test_pred == y_test) & mask).sum())
    class_incorrect.append(((test_pred != y_test) & mask).sum())

x = np.arange(len(config['names']))
ax8.bar(x, class_correct, label='Correct', color='lightgreen', edgecolor='black')
ax8.bar(x, class_incorrect, bottom=class_correct, label='Incorrect', 
        color='lightcoral', edgecolor='black')
ax8.set_xlabel('Class', fontweight='bold')
ax8.set_ylabel('Count', fontweight='bold')
ax8.set_title('Correct vs Incorrect Predictions per Class', fontweight='bold')
ax8.set_xticks(x)
ax8.set_xticklabels(config['names'])
ax8.legend()
ax8.grid(axis='y', alpha=0.3)

# 9. ROC Curve (One-vs-Rest)
ax9 = fig.add_subplot(gs[3, 0:2])
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
y_test_bin = label_binarize(y_test, classes=range(config['nc']))
for i in range(min(config['nc'], 5)):  # Plot first 5 classes to avoid clutter
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], test_probs[:, i])
    roc_auc = auc(fpr, tpr)
    ax9.plot(fpr, tpr, linewidth=2, label=f'Class {config["names"][i]} (AUC = {roc_auc:.2f})')
ax9.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
ax9.set_xlabel('False Positive Rate', fontweight='bold')
ax9.set_ylabel('True Positive Rate', fontweight='bold')
ax9.set_title('ROC Curves (One-vs-Rest)', fontweight='bold')
ax9.legend(loc='lower right', fontsize=8)
ax9.grid(alpha=0.3)

# 10. Performance metrics table
ax10 = fig.add_subplot(gs[3, 2:4])
ax10.axis('off')
metrics_data = [
    ['Metric', 'Value'],
    ['Train Samples', f'{len(y_train)}'],
    ['Val Samples', f'{len(y_val)}'],
    ['Test Samples', f'{len(y_test)}'],
    ['Features', f'{X_train.shape[1]}'],
    ['Train Accuracy', f'{train_acc:.4f}'],
    ['Val Accuracy', f'{val_acc:.4f}'],
    ['Test Accuracy', f'{test_acc:.4f}'],
    ['Avg Confidence', f'{max_probs.mean():.4f}'],
    ['Model Type', 'Gaussian NB'],
]
table = ax10.table(cellText=metrics_data, cellLoc='left', loc='center',
                 bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)
for i in range(len(metrics_data)):
    if i == 0:
        table[(i, 0)].set_facecolor('#4CAF50')
        table[(i, 1)].set_facecolor('#4CAF50')
        table[(i, 0)].set_text_props(weight='bold', color='white')
        table[(i, 1)].set_text_props(weight='bold', color='white')
ax10.set_title('Model Performance Summary', fontweight='bold', fontsize=12, pad=20)

plt.suptitle('Dense Naive Bayes - Comprehensive Performance Analysis', 
            fontsize=18, fontweight='bold', y=0.995)
plt.savefig('model_performance_comprehensive.png', dpi=300, bbox_inches='tight')
plt.show()
print("? Saved: model_performance_comprehensive.png")

# ==================== ADDITIONAL ANALYSIS ====================

# Feature importance visualization
fig2, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Feature variance analysis
feature_var = X_train_scaled.var(axis=0)
top_n = 100
top_indices = np.argsort(feature_var)[-top_n:]
axes[0, 0].bar(range(top_n), feature_var[top_indices], color='steelblue', edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Feature Index (Top 100)', fontweight='bold')
axes[0, 0].set_ylabel('Variance', fontweight='bold')
axes[0, 0].set_title('Top 100 Most Variable Features', fontweight='bold', fontsize=12)
axes[0, 0].grid(axis='y', alpha=0.3)

# 2. Class probability distributions
axes[0, 1].boxplot([test_probs[:, i] for i in range(config['nc'])], 
                    labels=config['names'], patch_artist=True)
axes[0, 1].set_xlabel('Class', fontweight='bold')
axes[0, 1].set_ylabel('Probability', fontweight='bold')
axes[0, 1].set_title('Probability Distribution per Class', fontweight='bold', fontsize=12)
axes[0, 1].grid(axis='y', alpha=0.3)

# 3. Learning curve simulation (train on subsets)
train_sizes = np.linspace(0.1, 1.0, 10)
train_scores = []
val_scores = []
for size in train_sizes:
    n_samples = int(len(X_train_scaled) * size)
    indices = np.random.choice(len(X_train_scaled), n_samples, replace=False)
    temp_model = GaussianNB(var_smoothing=1e-8)
    temp_model.fit(X_train_scaled[indices], y_train[indices])
    train_scores.append(accuracy_score(y_train[indices], temp_model.predict(X_train_scaled[indices])))
    val_scores.append(accuracy_score(y_val, temp_model.predict(X_val_scaled)))

axes[1, 0].plot(train_sizes * 100, train_scores, 'o-', linewidth=2, label='Train', color='blue')
axes[1, 0].plot(train_sizes * 100, val_scores, 'o-', linewidth=2, label='Validation', color='red')
axes[1, 0].set_xlabel('Training Set Size (%)', fontweight='bold')
axes[1, 0].set_ylabel('Accuracy', fontweight='bold')
axes[1, 0].set_title('Learning Curve', fontweight='bold', fontsize=12)
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# 4. Confidence vs Accuracy
confidence_bins = np.linspace(0, 1, 11)
bin_accuracies = []
for i in range(len(confidence_bins) - 1):
    mask = (max_probs >= confidence_bins[i]) & (max_probs < confidence_bins[i+1])
    if mask.sum() > 0:
        bin_acc = (test_pred[mask] == y_test[mask]).mean()
        bin_accuracies.append(bin_acc)
    else:
        bin_accuracies.append(0)

axes[1, 1].bar(range(len(bin_accuracies)), bin_accuracies, color='coral', edgecolor='black', alpha=0.7)
axes[1, 1].axhline(test_acc, color='green', linestyle='--', linewidth=2, label=f'Overall Acc: {test_acc:.3f}')
axes[1, 1].set_xlabel('Confidence Bin', fontweight='bold')
axes[1, 1].set_ylabel('Accuracy', fontweight='bold')
axes[1, 1].set_title('Accuracy vs Confidence Level', fontweight='bold', fontsize=12)
axes[1, 1].set_xticklabels([f'{i/10:.1f}' for i in range(11)], rotation=45)
axes[1, 1].legend()
axes[1, 1].grid(axis='y', alpha=0.3)

plt.suptitle('Advanced Model Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('advanced_analysis.png', dpi=300, bbox_inches='tight')
plt.show()
print("? Saved: advanced_analysis.png")

# Misclassified samples analysis
misclassified = np.where(test_pred != y_test)[0]
print(f"\n{'='*60}")
print(f"MISCLASSIFICATION ANALYSIS")
print(f"{'='*60}")
print(f"Total misclassified: {len(misclassified)} / {len(y_test)}")
if len(misclassified) > 0:
    print(f"\nMost common misclassifications:")
    errors = list(zip(y_test[misclassified], test_pred[misclassified]))
    from collections import Counter
    error_counts = Counter(errors).most_common(5)
    for (true, pred), count in error_counts:
        print(f"  True: {config['names'][true]} ? Predicted: {config['names'][pred]} ({count} times)")

print(f"\n{'='*60}")
print("? TRAINING COMPLETE!")
print(f"{'='*60}")
print(f"Final Results:")
print(f"  Train Accuracy: {train_acc:.4f}")
print(f"  Validation Accuracy: {val_acc:.4f}")
print(f"  Test Accuracy: {test_acc:.4f}")
print(f"  Total Features: {X_train.shape[1]}")
print(f"\nSaved Files:")
print(f"  - dense_naive_bayes_model.pkl (Model + Scaler)")
print(f"  - model_performance_comprehensive.png (Main results)")
print(f"  - advanced_analysis.png (Learning curves & analysis)")
print(f"{'='*60}\n")

# Instructions for loading model
print("To load and use the saved model:")
print("```python")
print("import pickle")
print("with open('dense_naive_bayes_model.pkl', 'rb') as f:")
print("    model_data = pickle.load(f)")
print("model = model_data['model']")
print("scaler = model_data['scaler']")
print("# Use: predictions = model.predict(scaler.transform(new_features))")
print("```")