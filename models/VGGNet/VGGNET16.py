import os
import yaml
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# ==================== CONFIGURATION ====================
YAML_PATH = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/data.yaml"
BATCH_SIZE = 32
IMG_SIZE = 224
NUM_CLASSES = 9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH = "apple_leaf_vgg16_best.pth"

# Training Hyperparameters
STAGE1_EPOCHS = 10     # Head training
STAGE2_EPOCHS = 15     # Fine-tuning
STAGE1_LR = 1e-3       # Fast learning for head
STAGE2_LR = 1e-5       # Slow, careful learning for backbone

print(f"?? Device: {DEVICE}")

# ==================== 1. DATASET LOADER (PRESERVED) ====================
class YoloClassificationDataset(Dataset):
    def __init__(self, yaml_path, split='train', transform=None):
        self.transform = transform
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        self.class_names = config['names']
        base_dir = Path(yaml_path).parent.resolve()
        yaml_rel_path = config.get(split)
        
        # Path resolution logic
        path_a = (base_dir / yaml_rel_path).resolve()
        clean_rel_path = yaml_rel_path.replace('../', '').replace('./', '')
        path_b = (base_dir / clean_rel_path).resolve()
        
        if path_a.exists():
            self.img_dir = path_a
        elif path_b.exists():
            self.img_dir = path_b
        else:
            raise FileNotFoundError(f"Could not find {split} images!")

        self.img_files = list(self.img_dir.glob("*.jpg")) + \
                         list(self.img_dir.glob("*.jpeg")) + \
                         list(self.img_dir.glob("*.png"))

        if len(self.img_files) == 0:
            raise ValueError(f"Found 0 images in {self.img_dir}")
        print(f"? Loaded {len(self.img_files)} images for {split}")

    def __len__(self): return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Robust label finding
        label_file = None
        possible_label_dir = img_path.parent.parent / "labels"
        if possible_label_dir.exists():
            label_file = possible_label_dir / (img_path.stem + ".txt")
        
        class_id = 0
        if label_file and label_file.exists():
            with open(label_file, "r") as f:
                line = f.readline().strip().split()
                if line: class_id = int(line[0])
        
        if self.transform: image = self.transform(image)
        return image, class_id

# ==================== 2. ENHANCED AUGMENTATION ====================
stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# Stronger augmentation for better generalization
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)), # Better than simple resize
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

# ==================== 3. UTILITIES ====================
class EarlyStopping:
    """Stops training if validation loss doesn't improve after 'patience' epochs"""
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def save_downloadable_model(model, path):
    """Saves the model state dictionary for downloading"""
    print(f"\n?? Saving best model to {path}...")
    torch.save(model.state_dict(), path)
    print(f"? Model saved! You can now download '{path}'")

# ==================== 4. MODEL BUILDER ====================
def build_vgg_model(num_classes):
    print("???  Initializing VGG16-BN...")
    model = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
    
    # Modified classifier with stronger regularization
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 4096),
        nn.ReLU(True),
        nn.Dropout(0.6), # Increased dropout
        nn.Linear(4096, 4096),
        nn.ReLU(True),
        nn.Dropout(0.6),
        nn.Linear(4096, num_classes)
    )
    return model

# ==================== 5. ADVANCED TRAINING ENGINE ====================
def run_epoch(model, loader, criterion, optimizer, device, is_train=True):
    if is_train: model.train()
    else: model.eval()
    
    running_loss, correct, total = 0.0, 0, 0
    
    # Context manager: grad enabled only for training
    with torch.set_grad_enabled(is_train):
        for X, y in tqdm(loader, leave=False):
            X, y = X.to(device), y.to(device)
            
            if is_train: optimizer.zero_grad()
            
            outputs = model(X)
            loss = criterion(outputs, y)
            
            if is_train:
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item() * X.size(0)
            _, pred = outputs.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
            
    return running_loss / total, 100 * correct / total

def train_engine():
    # 1. Load Data
    train_ds = YoloClassificationDataset(YAML_PATH, 'train', train_tf)
    val_ds = YoloClassificationDataset(YAML_PATH, 'val', val_tf)
    test_ds = YoloClassificationDataset(YAML_PATH, 'test', val_tf)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_vgg_model(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1) # Smooths labels for better generalization
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    early_stopper = EarlyStopping(patience=5)

    # ---------------- STAGE 1: HEAD ONLY ----------------
    print("\n?? STAGE 1: Training Head Only (Backbone Frozen)")
    for param in model.features.parameters():
        param.requires_grad = False
    
    optimizer = optim.AdamW(model.classifier.parameters(), lr=STAGE1_LR, weight_decay=1e-3)
    
    for epoch in range(STAGE1_EPOCHS):
        t_loss, t_acc = run_epoch(model, train_loader, criterion, optimizer, DEVICE, True)
        v_loss, v_acc = run_epoch(model, val_loader, criterion, optimizer, DEVICE, False)
        
        print(f"Epoch {epoch+1}/{STAGE1_EPOCHS} | Train: {t_loss:.4f} ({t_acc:.1f}%) | Val: {v_loss:.4f} ({v_acc:.1f}%)")
        
        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss); history['val_acc'].append(v_acc)
        
        if v_acc > best_acc:
            best_acc = v_acc
            best_model_wts = copy.deepcopy(model.state_dict())

    # ---------------- STAGE 2: FINE TUNING ----------------
    print("\n?? STAGE 2: Fine-Tuning (Unfreezing last block)")
    
    # Load best weights from Stage 1 before starting Stage 2
    model.load_state_dict(best_model_wts)
    
    # Unfreeze the last block of VGG (Standard practice)
    # VGG16 features has 31 layers. Unfreezing from layer 24 onwards.
    for param in model.features[24:].parameters():
        param.requires_grad = True
        
    optimizer = optim.AdamW(model.parameters(), lr=STAGE2_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3, verbose=True)
    
    for epoch in range(STAGE2_EPOCHS):
        current_epoch = STAGE1_EPOCHS + epoch + 1
        t_loss, t_acc = run_epoch(model, train_loader, criterion, optimizer, DEVICE, True)
        v_loss, v_acc = run_epoch(model, val_loader, criterion, optimizer, DEVICE, False)
        
        scheduler.step(v_acc)
        early_stopper(v_loss)
        
        print(f"Epoch {current_epoch}/{STAGE1_EPOCHS+STAGE2_EPOCHS} | Train: {t_loss:.4f} ({t_acc:.1f}%) | Val: {v_loss:.4f} ({v_acc:.1f}%)")
        
        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss); history['val_acc'].append(v_acc)
        
        if v_acc > best_acc:
            best_acc = v_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            
        if early_stopper.early_stop:
            print("?? Early stopping triggered!")
            break

    # Load best model weights before returning
    model.load_state_dict(best_model_wts)
    save_downloadable_model(model, SAVE_PATH)
    
    return model, history, test_loader, train_ds.class_names

# ==================== 6. EVALUATION & GRAPHS ====================
if __name__ == "__main__":
    model, history, test_loader, class_names = train_engine()
    
    # Evaluate
    model.eval()
    y_true, y_pred = [], []
    print("\n?? Evaluating on Test Set...")
    
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(DEVICE)
            outputs = model(X)
            _, pred = outputs.max(1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())

    # Reports
    print("\n" + "="*40 + "\nCLASSIFICATION REPORT\n" + "="*40)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Visualization
    plt.figure(figsize=(15, 5))
    
    # Accuracy
    plt.subplot(1, 3, 1)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Validation')
    plt.axvline(x=STAGE1_EPOCHS, color='r', linestyle='--', alpha=0.5, label='Fine-tune Start')
    plt.title('Accuracy'); plt.legend(); plt.grid(True, alpha=0.3)
    
    # Loss
    plt.subplot(1, 3, 2)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Validation')
    plt.axvline(x=STAGE1_EPOCHS, color='r', linestyle='--', alpha=0.5, label='Fine-tune Start')
    plt.title('Loss'); plt.legend(); plt.grid(True, alpha=0.3)
    
    # Confusion Matrix
    plt.subplot(1, 3, 3)
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    
    plt.tight_layout()
    plt.savefig('vggnet_advanced_results.png', dpi=300)
    print("\n? All Done! Results saved to 'vggnet_advanced_results.png'")
    print(f"?? Model file ready for download: {SAVE_PATH}")