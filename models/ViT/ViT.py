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
YAML_PATH = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/data.yaml"  # Path to your config file
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4  # ViT prefers smaller Learning Rates
IMG_SIZE = 224
NUM_CLASSES = 9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"?? Device: {DEVICE}")

# ==================== 1. DATASET LOADER (ROBOFLOW/YOLO) ====================
class YoloViTDataset(Dataset):
    def __init__(self, yaml_path, split='train', transform=None):
        self.transform = transform
        
        # Load YAML
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        self.class_names = config['names']
        
        # Smart Path Resolution
        base_dir = Path(yaml_path).parent.resolve()
        yaml_rel_path = config.get(split)
        
        # Check Path A (Exact relative) vs Path B (Local folder)
        path_a = (base_dir / yaml_rel_path).resolve()
        clean_rel_path = yaml_rel_path.replace('../', '').replace('./', '')
        path_b = (base_dir / clean_rel_path).resolve()
        
        if path_a.exists():
            self.img_dir = path_a
        elif path_b.exists():
            self.img_dir = path_b
        else:
            raise FileNotFoundError(f"Could not find {split} images at {path_a} or {path_b}")

        # Gather Images
        self.img_files = list(self.img_dir.glob("*.jpg")) + \
                         list(self.img_dir.glob("*.jpeg")) + \
                         list(self.img_dir.glob("*.png"))
        
        if not self.img_files:
            raise ValueError(f"No images found in {self.img_dir}")
            
        print(f"? Loaded {len(self.img_files)} images for {split}")

    def __len__(self): return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Parse YOLO Label (.txt file in 'labels' folder)
        label_dir = img_path.parent.parent / "labels"
        label_path = label_dir / (img_path.stem + ".txt")
        
        class_id = 0
        if label_path.exists():
            with open(label_path, "r") as f:
                content = f.readline().strip().split()
                if content: class_id = int(content[0])
        
        if self.transform: image = self.transform(image)
        return image, class_id

# ==================== 2. TRANSFORMS (VIT SPECIFIC) ====================
# ViT standard normalization (ImageNet stats)
norm_stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(*norm_stats)
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(*norm_stats)
])

# ==================== 3. MODEL: DENSE ViT-B/16 ====================
def build_vit_model(num_classes):
    print("???  Initializing Vision Transformer (ViT-B/16)...")
    
    # Load Pretrained Weights (Transfer Learning)
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1
    model = models.vit_b_16(weights=weights)
    
    # Freeze Encoder Layers (Optional: speeds up training, prevents overfitting)
    for param in model.encoder.parameters():
        param.requires_grad = False
        
    # Unfreeze the last encoder block for fine-tuning
    for param in model.encoder.layers.encoder_layer_11.parameters():
        param.requires_grad = True

    # Replace Classification Head
    # ViT Head is usually: (head): Linear(in_features=768, out_features=1000)
    model.heads = nn.Sequential(
        nn.Linear(768, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    
    return model

# ==================== 4. TRAINING ENGINE ====================
def train_model():
    # Load Data
    train_ds = YoloViTDataset(YAML_PATH, 'train', train_tf)
    val_ds = YoloViTDataset(YAML_PATH, 'val', val_tf)
    test_ds = YoloViTDataset(YAML_PATH, 'test', val_tf)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Setup
    model = build_vit_model(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    
    # Scheduler: Cosine Decay with Warmup is standard for ViT
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print("\n?? Starting Training...")
    for epoch in range(EPOCHS):
        # --- Train ---
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            X, y = X.to(DEVICE), y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X.size(0)
            _, pred = outputs.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
            
        # --- Validate ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                outputs = model(X)
                loss = criterion(outputs, y)
                val_loss += loss.item() * X.size(0)
                _, pred = outputs.max(1)
                val_correct += pred.eq(y).sum().item()
                val_total += y.size(0)

        # Stats
        t_loss = train_loss / total
        t_acc = 100 * correct / total
        v_loss = val_loss / val_total
        v_acc = 100 * val_correct / val_total
        
        scheduler.step()
        
        print(f"   Train: Loss {t_loss:.4f}, Acc {t_acc:.2f}% | Val: Loss {v_loss:.4f}, Acc {v_acc:.2f}%")
        
        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss); history['val_acc'].append(v_acc)

        if v_acc > best_acc:
            best_acc = v_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, "vit_best_model.pth")

    model.load_state_dict(best_weights)
    return model, history, test_loader, train_ds.class_names

# ==================== 5. RESULTS & GRAPHS ====================
if __name__ == "__main__":
    try:
        model, history, test_loader, class_names = train_model()
        
        # Test Evaluation
        print("\n?? Evaluating on Test Set...")
        model.eval()
        y_true, y_pred = [], []
        
        with torch.no_grad():
            for X, y in test_loader:
                X = X.to(DEVICE)
                outputs = model(X)
                _, pred = outputs.max(1)
                y_true.extend(y.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())

        # 1. Classification Report
        print("\n" + "="*40 + "\nCLASSIFICATION REPORT\n" + "="*40)
        print(classification_report(y_true, y_pred, target_names=class_names))

        # 2. Plots
        plt.figure(figsize=(18, 5))

        # Accuracy
        plt.subplot(1, 3, 1)
        plt.plot(history['train_acc'], label='Train Acc', linewidth=2)
        plt.plot(history['val_acc'], label='Val Acc', linewidth=2)
        plt.title('Accuracy Curve'); plt.xlabel('Epoch'); plt.ylabel('%'); plt.legend(); plt.grid(True, alpha=0.3)

        # Loss
        plt.subplot(1, 3, 2)
        plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
        plt.plot(history['val_loss'], label='Val Loss', linewidth=2)
        plt.title('Loss Curve'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, alpha=0.3)

        # Confusion Matrix
        plt.subplot(1, 3, 3)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('Actual')

        plt.tight_layout()
        plt.savefig('vit_results.png', dpi=300)
        print("\n? Saved results to 'vit_results.png'")
        print("?? Best model saved as 'vit_best_model.pth'")
        plt.show()

    except Exception as e:
        print(f"\n? Error: {e}")
        print("Tip: Check your data.yaml path and ensure images are in the correct folders.")