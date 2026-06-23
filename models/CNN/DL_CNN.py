# Dense CNN for Apple Leaf Classification
# Optimized for Google Colab with GPU support

import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import yaml
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ==================== GPU SETUP ====================
print("="*60)
print("GPU CONFIGURATION")
print("="*60)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"? GPU Available: {len(gpus)} GPU(s)")
        print(f"  Device: {gpus[0].name}")
    except RuntimeError as e:
        print(e)
else:
    print("? No GPU found, using CPU")
print(f"TensorFlow version: {tf.__version__}")
print("="*60 + "\n")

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
n_classes = config['nc']
class_names = config['names']
print(f"Classes: {n_classes}, Names: {class_names}\n")

# ==================== 2. PREPARE DATA STRUCTURE ====================
def prepare_classification_structure(base_dir, config):
    """Convert YOLO format to classification format"""
    cls_base = base_dir / 'classification_dataset'
    cls_base.mkdir(exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        # Get paths
        yaml_key = 'valid' if split == 'val' and 'valid' in config else split
        img_path = config.get(yaml_key, '')
        if not img_path:
            continue
            
        img_path = img_path.replace('../', '')
        img_dir = base_dir / img_path
        label_dir = img_dir.parent / 'labels'
        
        if not img_dir.exists():
            continue
        
        # Create classification structure
        split_dir = cls_base / split
        split_dir.mkdir(exist_ok=True)
        
        for class_id in range(n_classes):
            (split_dir / str(class_id)).mkdir(exist_ok=True)
        
        # Organize images by class
        print(f"Organizing {split} set...")
        image_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
        
        for img_file in tqdm(image_files):
            label_file = label_dir / f"{img_file.stem}.txt"
            if label_file.exists():
                with open(label_file, 'r') as f:
                    class_id = int(f.readline().split()[0])
                
                dest = split_dir / str(class_id) / img_file.name
                if not dest.exists():
                    try:
                        dest.symlink_to(img_file.absolute())
                    except:
                        import shutil
                        shutil.copy(img_file, dest)
    
    return cls_base

cls_base = prepare_classification_structure(base_dir, config)
print(f"\n? Classification structure created at: {cls_base}\n")

# ==================== 3. DATA AUGMENTATION & LOADING ====================
IMG_SIZE = 224
BATCH_SIZE = 32

# Training data with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)

# Validation and test data (no augmentation)
val_test_datagen = ImageDataGenerator(rescale=1./255)

# Load data
train_generator = train_datagen.flow_from_directory(
    cls_base / 'train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_test_datagen.flow_from_directory(
    cls_base / 'val',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = val_test_datagen.flow_from_directory(
    cls_base / 'test',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")
print(f"Test samples: {test_generator.samples}\n")

# ==================== 4. BUILD DENSE CNN MODEL ====================
def build_dense_cnn(input_shape=(224, 224, 3), num_classes=9):
    """Build a dense CNN architecture"""
    model = models.Sequential([
        # Block 1
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 4
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(1024, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

# Build and compile model
model = build_dense_cnn(num_classes=n_classes)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_accuracy')]
)

print("="*60)
print("MODEL ARCHITECTURE")
print("="*60)
model.summary()
print("="*60 + "\n")

# ==================== TRAIN MODEL ====================
# Callbacks
callbacks = [
    ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)
]

print("="*60)
print("TRAINING DENSE CNN")
print("="*60)

EPOCHS = 50

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

print("\n? Training completed!\n")

# Save final model
model.save('dense_cnn_final.h5')
print("? Model saved as 'dense_cnn_final.h5'\n")

# ==================== 5. EVALUATE & VISUALIZE ====================

# Evaluate on test set
print("="*60)
print("TEST SET EVALUATION")
print("="*60)

test_loss, test_acc, test_top3 = model.evaluate(test_generator, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Top-3 Accuracy: {test_top3:.4f}\n")

# Get predictions
test_generator.reset()
y_pred_probs = model.predict(test_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes

# Confusion matrix and classification report
cm = confusion_matrix(y_true, y_pred)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# ==================== COMPREHENSIVE VISUALIZATIONS ====================

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(4, 4, hspace=0.35, wspace=0.35)

# 1. Training History - Loss
ax1 = fig.add_subplot(gs[0, 0:2])
ax1.plot(history.history['loss'], label='Train Loss', linewidth=2, color='blue')
ax1.plot(history.history['val_loss'], label='Val Loss', linewidth=2, color='red')
ax1.set_xlabel('Epoch', fontweight='bold')
ax1.set_ylabel('Loss', fontweight='bold')
ax1.set_title('Training and Validation Loss', fontweight='bold', fontsize=14)
ax1.legend()
ax1.grid(alpha=0.3)

# 2. Training History - Accuracy
ax2 = fig.add_subplot(gs[0, 2:4])
ax2.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2, color='blue')
ax2.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2, color='red')
ax2.set_xlabel('Epoch', fontweight='bold')
ax2.set_ylabel('Accuracy', fontweight='bold')
ax2.set_title('Training and Validation Accuracy', fontweight='bold', fontsize=14)
ax2.legend()
ax2.grid(alpha=0.3)

# 3. Confusion Matrix
ax3 = fig.add_subplot(gs[1:3, 0:2])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'}, ax=ax3, linewidths=0.5)
ax3.set_xlabel('Predicted', fontsize=12, fontweight='bold')
ax3.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax3.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

# 4. Per-class Accuracy
ax4 = fig.add_subplot(gs[1, 2])
class_acc = cm.diagonal() / cm.sum(axis=1)
colors = sns.color_palette('husl', n_classes)
bars = ax4.barh(class_names, class_acc, color=colors, edgecolor='black')
ax4.set_xlabel('Accuracy', fontweight='bold')
ax4.set_title('Per-Class Accuracy', fontweight='bold')
ax4.set_xlim([0, 1])
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax4.text(width, bar.get_y() + bar.get_height()/2, 
            f'{class_acc[i]:.3f}', ha='left', va='center', fontweight='bold', fontsize=8)

# 5. Prediction Confidence
ax5 = fig.add_subplot(gs[1, 3])
max_probs = y_pred_probs.max(axis=1)
correct_probs = max_probs[y_pred == y_true]
incorrect_probs = max_probs[y_pred != y_true]
ax5.hist(correct_probs, bins=30, alpha=0.7, label='Correct', color='green', edgecolor='black')
ax5.hist(incorrect_probs, bins=30, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
ax5.set_xlabel('Confidence', fontweight='bold')
ax5.set_ylabel('Frequency', fontweight='bold')
ax5.set_title('Prediction Confidence', fontweight='bold')
ax5.legend()

# 6. Top-3 Accuracy
ax6 = fig.add_subplot(gs[2, 2])
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]
accuracies = [train_acc, val_acc, test_acc]
labels = ['Train', 'Val', 'Test']
colors_acc = ['#2ecc71', '#3498db', '#e74c3c']
bars = ax6.bar(labels, accuracies, color=colors_acc, edgecolor='black', linewidth=1.5)
ax6.set_ylabel('Accuracy', fontweight='bold')
ax6.set_title('Accuracy Comparison', fontweight='bold')
ax6.set_ylim([0, 1])
ax6.grid(axis='y', alpha=0.3)
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{accuracies[i]:.3f}', ha='center', va='bottom', fontweight='bold')

# 7. Correct vs Incorrect
ax7 = fig.add_subplot(gs[2, 3])
correct = (y_pred == y_true).sum()
incorrect = len(y_true) - correct
ax7.pie([correct, incorrect], labels=['Correct', 'Incorrect'], 
       autopct='%1.1f%%', colors=['#90EE90', '#FFB6C1'], 
       startangle=90, explode=(0.1, 0), shadow=True)
ax7.set_title(f'Test Predictions\nAcc: {test_acc:.2%}', fontweight='bold')

# 8. Learning Rate History
ax8 = fig.add_subplot(gs[3, 0])
if 'lr' in history.history:
    ax8.plot(history.history['lr'], linewidth=2, color='purple')
    ax8.set_xlabel('Epoch', fontweight='bold')
    ax8.set_ylabel('Learning Rate', fontweight='bold')
    ax8.set_title('Learning Rate Schedule', fontweight='bold')
    ax8.set_yscale('log')
    ax8.grid(alpha=0.3)
else:
    ax8.text(0.5, 0.5, 'LR history not available', ha='center', va='center')
    ax8.axis('off')

# 9. Class Distribution
ax9 = fig.add_subplot(gs[3, 1])
train_dist = np.bincount(train_generator.classes, minlength=n_classes)
test_dist = np.bincount(y_true, minlength=n_classes)
x = np.arange(n_classes)
width = 0.35
ax9.bar(x - width/2, train_dist, width, label='Train', color='lightcoral')
ax9.bar(x + width/2, test_dist, width, label='Test', color='lightgreen')
ax9.set_xlabel('Class', fontweight='bold')
ax9.set_ylabel('Count', fontweight='bold')
ax9.set_title('Dataset Distribution', fontweight='bold')
ax9.set_xticks(x)
ax9.set_xticklabels(class_names)
ax9.legend()
ax9.grid(axis='y', alpha=0.3)

# 10. Performance Summary Table
ax10 = fig.add_subplot(gs[3, 2:4])
ax10.axis('off')
metrics_data = [
    ['Metric', 'Value'],
    ['Train Samples', f'{train_generator.samples}'],
    ['Val Samples', f'{val_generator.samples}'],
    ['Test Samples', f'{test_generator.samples}'],
    ['Train Accuracy', f'{train_acc:.4f}'],
    ['Val Accuracy', f'{val_acc:.4f}'],
    ['Test Accuracy', f'{test_acc:.4f}'],
    ['Test Top-3 Acc', f'{test_top3:.4f}'],
    ['Parameters', f'{model.count_params():,}'],
]
table = ax10.table(cellText=metrics_data, cellLoc='left', loc='center', bbox=[0, 0, 1, 1])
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

plt.suptitle('Dense CNN - Comprehensive Performance Analysis', 
            fontsize=18, fontweight='bold', y=0.995)
plt.savefig('cnn_performance_comprehensive.png', dpi=300, bbox_inches='tight')
plt.show()
print("? Saved: cnn_performance_comprehensive.png")

# ==================== ADDITIONAL VISUALIZATIONS ====================

fig2, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Per-class Precision, Recall, F1
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None)
x_classes = np.arange(n_classes)
width = 0.25
axes[0, 0].bar(x_classes - width, precision, width, label='Precision', color='skyblue')
axes[0, 0].bar(x_classes, recall, width, label='Recall', color='lightcoral')
axes[0, 0].bar(x_classes + width, f1, width, label='F1-Score', color='lightgreen')
axes[0, 0].set_xlabel('Class', fontweight='bold')
axes[0, 0].set_ylabel('Score', fontweight='bold')
axes[0, 0].set_title('Per-Class Metrics', fontweight='bold', fontsize=14)
axes[0, 0].set_xticks(x_classes)
axes[0, 0].set_xticklabels(class_names)
axes[0, 0].legend()
axes[0, 0].grid(axis='y', alpha=0.3)

# 2. ROC Curves
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
y_true_bin = label_binarize(y_true, classes=range(n_classes))
for i in range(min(n_classes, 5)):  # Plot first 5 classes
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    axes[0, 1].plot(fpr, tpr, linewidth=2, label=f'Class {class_names[i]} (AUC={roc_auc:.2f})')
axes[0, 1].plot([0, 1], [0, 1], 'k--', linewidth=2)
axes[0, 1].set_xlabel('False Positive Rate', fontweight='bold')
axes[0, 1].set_ylabel('True Positive Rate', fontweight='bold')
axes[0, 1].set_title('ROC Curves', fontweight='bold', fontsize=14)
axes[0, 1].legend(loc='lower right', fontsize=8)
axes[0, 1].grid(alpha=0.3)

# 3. Class-wise Correct/Incorrect
class_correct = []
class_incorrect = []
for i in range(n_classes):
    mask = y_true == i
    class_correct.append(((y_pred == y_true) & mask).sum())
    class_incorrect.append(((y_pred != y_true) & mask).sum())

x = np.arange(n_classes)
axes[1, 0].bar(x, class_correct, label='Correct', color='lightgreen', edgecolor='black')
axes[1, 0].bar(x, class_incorrect, bottom=class_correct, label='Incorrect', 
              color='lightcoral', edgecolor='black')
axes[1, 0].set_xlabel('Class', fontweight='bold')
axes[1, 0].set_ylabel('Count', fontweight='bold')
axes[1, 0].set_title('Predictions per Class', fontweight='bold', fontsize=14)
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(class_names)
axes[1, 0].legend()
axes[1, 0].grid(axis='y', alpha=0.3)

# 4. Training Metrics Combined
ax_twin = axes[1, 1].twinx()
axes[1, 1].plot(history.history['accuracy'], 'b-', linewidth=2, label='Train Acc')
axes[1, 1].plot(history.history['val_accuracy'], 'b--', linewidth=2, label='Val Acc')
ax_twin.plot(history.history['loss'], 'r-', linewidth=2, label='Train Loss')
ax_twin.plot(history.history['val_loss'], 'r--', linewidth=2, label='Val Loss')
axes[1, 1].set_xlabel('Epoch', fontweight='bold')
axes[1, 1].set_ylabel('Accuracy', color='b', fontweight='bold')
ax_twin.set_ylabel('Loss', color='r', fontweight='bold')
axes[1, 1].set_title('Training Progress', fontweight='bold', fontsize=14)
lines1, labels1 = axes[1, 1].get_legend_handles_labels()
lines2, labels2 = ax_twin.get_legend_handles_labels()
axes[1, 1].legend(lines1 + lines2, labels1 + labels2, loc='center right')
axes[1, 1].grid(alpha=0.3)

plt.suptitle('Dense CNN - Detailed Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('cnn_detailed_analysis.png', dpi=300, bbox_inches='tight')
plt.show()
print("? Saved: cnn_detailed_analysis.png")

# ==================== FINAL SUMMARY ====================
print(f"\n{'='*60}")
print("? TRAINING COMPLETE!")
print(f"{'='*60}")
print(f"Final Results:")
print(f"  Train Accuracy: {train_acc:.4f}")
print(f"  Validation Accuracy: {val_acc:.4f}")
print(f"  Test Accuracy: {test_acc:.4f}")
print(f"  Test Top-3 Accuracy: {test_top3:.4f}")
print(f"  Total Parameters: {model.count_params():,}")
print(f"\nSaved Files:")
print(f"  - best_model.h5 (Best model during training)")
print(f"  - dense_cnn_final.h5 (Final trained model)")
print(f"  - cnn_performance_comprehensive.png")
print(f"  - cnn_detailed_analysis.png")
print(f"{'='*60}\n")

print("To load and use the model:")
print("```python")
print("from tensorflow import keras")
print("model = keras.models.load_model('best_model.h5')")
print("# predictions = model.predict(new_images)")
print("```")