# Hybrid Quantum-ResNet for Apple Leaf Classification
# Adapted for YOLO dataset structure

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import pennylane as qml
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from pathlib import Path
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==================== CONFIG ====================
YAML_PATH = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/data.yaml"
BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-4
N_QUBITS = 8
SAVE_PATH = "hybrid_quantum_resnet_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("="*60)
print("HYBRID QUANTUM-RESNET CONFIGURATION")
print("="*60)
print("Device: {}".format(device))
print("Qubits: {}".format(N_QUBITS))
print("Batch Size: {}".format(BATCH_SIZE))
print("Epochs: {}".format(EPOCHS))
print("="*60)
print()

# ==================== LOAD YOLO DATASET ====================
with open(YAML_PATH, 'r') as f:
    config = yaml.safe_load(f)

base_dir = Path(YAML_PATH).parent
n_classes = config['nc']
class_names = config['names']

print("Classes: {}, Names: {}".format(n_classes, class_names))
print()

class YOLODataset(Dataset):
    """YOLO format dataset loader"""
    def __init__(self, base_dir, config, split='train', transform=None):
        self.transform = transform
        self.samples = []
        
        yaml_key = 'valid' if split == 'val' and 'valid' in config else split
        img_path = config.get(yaml_key, '')
        if img_path:
            img_path = img_path.replace('../', '')
            img_dir = base_dir / img_path
            label_dir = img_dir.parent / 'labels'
            
            if img_dir.exists():
                image_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
                for img_file in image_files:
                    label_file = label_dir / (img_file.stem + '.txt')
                    if label_file.exists():
                        with open(label_file, 'r') as f:
                            class_id = int(f.readline().split()[0])
                        self.samples.append((str(img_file), class_id))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ==================== DATA TRANSFORMS ====================
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3)
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets
train_dataset = YOLODataset(base_dir, config, 'train', train_tf)
val_dataset = YOLODataset(base_dir, config, 'val', val_tf)
test_dataset = YOLODataset(base_dir, config, 'test', val_tf)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print("Training samples: {}".format(len(train_dataset)))
print("Validation samples: {}".format(len(val_dataset)))
print("Test samples: {}".format(len(test_dataset)))
print()

# ==================== QUANTUM LAYER ====================
dev_q = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev_q, interface="torch")
def qnode(inputs, weights):
    """Enhanced quantum circuit"""
    # Angle embedding
    qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS))
    
    # Strongly entangling layers
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    
    # Measurements
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

weight_shapes = {"weights": (4, N_QUBITS, 3)}  # Deeper: 4 layers
q_layer = qml.qnn.TorchLayer(qnode, weight_shapes)

class QuantumFiLM(nn.Module):
    """Quantum Feature-wise Linear Modulation"""
    def __init__(self, n_qubits=N_QUBITS):
        super().__init__()
        self.n_qubits = n_qubits
        
        # ResNet50 layer2 output has 512 channels
        self.in_channels = 512 
        
        # Attention mechanism: input must match layer2 channels (512)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.in_channels, n_qubits), # Changed 256 -> 512 (via variable)
            nn.Tanh()
        )
        w
        # Quantum-to-classical mapping
        # Must output 2 values (scale/shift) for EACH of the 512 channels
        self.fc = nn.Sequential(
            nn.Linear(n_qubits, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, self.in_channels * 2)  # Changed 256*2 -> 512*2
        )

    def forward(self, x):
        B, C, H, W = x.shape # C will be 512 here
        
        # Extract quantum features
        pooled = self.attention(x)
        pooled = pooled * np.pi  # Scale to quantum range
        
        # Quantum processing
        q_out = q_layer(pooled).float()
        
        # Generate scale and shift
        film_params = self.fc(q_out)
        scale, shift = torch.chunk(film_params, 2, dim=1)
        
        # Apply FiLM
        scale = scale.view(B, C, 1, 1)
        shift = shift.view(B, C, 1, 1)
        
        return x * (1 + scale.tanh()) + shift.tanh()

# ==================== HYBRID MODEL ====================
class HybridQuantumResNet(nn.Module):
    """Hybrid Quantum-Classical ResNet"""
    def __init__(self, n_classes=9, n_qubits=N_QUBITS):
        super().__init__()
        
        # Load pretrained ResNet
        self.backbone = models.resnet50(pretrained=True)
        
        # Replace first conv for RGB (keep 3 channels)
        # self.backbone.conv1 already handles RGB
        
        # Insert quantum layer after layer2
        self.quantum_film = QuantumFiLM(n_qubits)
        
        # Extract ResNet layers
        self.layer1 = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool,
            self.backbone.layer1,
            self.backbone.layer2
        )
        
        self.layer2 = nn.Sequential(
            self.backbone.layer3,
            self.backbone.layer4
        )
        
        # Enhanced classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        # First ResNet layers
        x = self.layer1(x)
        
        # Quantum modulation
        x = self.quantum_film(x)
        
        # Remaining ResNet layers
        x = self.layer2(x)
        
        # Classification
        x = self.avgpool(x)
        x = self.head(x)
        
        return x

model = HybridQuantumResNet(n_classes=n_classes, n_qubits=N_QUBITS).to(device)

print("="*60)
print("MODEL ARCHITECTURE")
print("="*60)
print("Total parameters: {:,}".format(sum(p.numel() for p in model.parameters())))
print("Trainable parameters: {:,}".format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
print("="*60)
print()

# ==================== TRAINING SETUP ====================
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# ==================== TRAINING LOOP ====================
print("="*60)
print("TRAINING HYBRID QUANTUM-RESNET")
print("="*60)

best_val_acc = 0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

for epoch in range(EPOCHS):
    # Train
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for x, y in tqdm(train_loader, desc="Epoch {}/{}".format(epoch+1, EPOCHS)):
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * x.size(0)
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()

    train_loss /= len(train_loader.dataset)
    train_acc = 100. * correct / total

    # Validate
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            
            val_loss += loss.item() * x.size(0)
            _, predicted = outputs.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
            
            y_true.extend(y.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    val_loss /= len(val_loader.dataset)
    val_acc = 100. * correct / total

    # Update history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    scheduler.step()

    print("Epoch {}/{} | Train Loss: {:.4f}, Acc: {:.2f}% | Val Loss: {:.4f}, Acc: {:.2f}%".format(
        epoch+1, EPOCHS, train_loss, train_acc, val_loss, val_acc))

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "class_names": class_names,
            "n_qubits": N_QUBITS,
            "n_classes": n_classes,
            "val_acc": val_acc
        }, SAVE_PATH)
        print("  Best model saved! Val Acc: {:.2f}%".format(val_acc))
    print()

print("Training completed!")
print()

# ==================== TEST EVALUATION ====================
print("="*60)
print("TEST SET EVALUATION")
print("="*60)

model.load_state_dict(torch.load(SAVE_PATH)["model_state"])
model.eval()

test_loss = 0
correct = 0
total = 0
y_true, y_pred, y_probs = [], [], []

with torch.no_grad():
    for x, y in tqdm(test_loader, desc="Testing"):
        x, y = x.to(device), y.to(device)
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        loss = criterion(outputs, y)
        
        test_loss += loss.item() * x.size(0)
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
        
        y_true.extend(y.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())

test_loss /= len(test_loader.dataset)
test_acc = 100. * correct / total

print("Test Loss: {:.4f}".format(test_loss))
print("Test Accuracy: {:.2f}%".format(test_acc))
print()

# Classification Report
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)
print()

# ==================== VISUALIZATIONS ====================
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Training curves
axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
axes[0, 0].set_xlabel('Epoch', fontweight='bold')
axes[0, 0].set_ylabel('Loss', fontweight='bold')
axes[0, 0].set_title('Loss Curves', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

axes[0, 1].plot(history['train_acc'], label='Train Acc', linewidth=2)
axes[0, 1].plot(history['val_acc'], label='Val Acc', linewidth=2)
axes[0, 1].set_xlabel('Epoch', fontweight='bold')
axes[0, 1].set_ylabel('Accuracy (%)', fontweight='bold')
axes[0, 1].set_title('Accuracy Curves', fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            ax=axes[0, 2])
axes[0, 2].set_xlabel('Predicted', fontweight='bold')
axes[0, 2].set_ylabel('Actual', fontweight='bold')
axes[0, 2].set_title('Confusion Matrix', fontweight='bold')

# Per-class accuracy
class_acc = cm.diagonal() / cm.sum(axis=1)
axes[1, 0].barh(class_names, class_acc, color=sns.color_palette('husl', n_classes))
axes[1, 0].set_xlabel('Accuracy', fontweight='bold')
axes[1, 0].set_title('Per-Class Accuracy', fontweight='bold')
axes[1, 0].set_xlim([0, 1])

# Prediction confidence
y_probs = np.array(y_probs)
max_probs = y_probs.max(axis=1)
y_true = np.array(y_true)
y_pred = np.array(y_pred)
correct_probs = max_probs[y_pred == y_true]
incorrect_probs = max_probs[y_pred != y_true]
axes[1, 1].hist(correct_probs, bins=20, alpha=0.7, label='Correct', color='green')
axes[1, 1].hist(incorrect_probs, bins=20, alpha=0.7, label='Incorrect', color='red')
axes[1, 1].set_xlabel('Confidence', fontweight='bold')
axes[1, 1].set_ylabel('Frequency', fontweight='bold')
axes[1, 1].set_title('Prediction Confidence', fontweight='bold')
axes[1, 1].legend()

# Accuracy comparison
accuracies = [history['train_acc'][-1], history['val_acc'][-1], test_acc]
labels = ['Train', 'Val', 'Test']
axes[1, 2].bar(labels, accuracies, color=['#2ecc71', '#3498db', '#e74c3c'])
axes[1, 2].set_ylabel('Accuracy (%)', fontweight='bold')
axes[1, 2].set_title('Accuracy Comparison', fontweight='bold')
for i, acc in enumerate(accuracies):
    axes[1, 2].text(i, acc + 1, '{:.1f}%'.format(acc), ha='center', fontweight='bold')

plt.suptitle('Hybrid Quantum-ResNet Performance Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('hybrid_quantum_resnet_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("Results saved!")

# ==================== FINAL SUMMARY ====================
print()
print("="*60)
print("TRAINING COMPLETE!")
print("="*60)
print("Architecture: Hybrid Quantum-ResNet50")
print("Quantum Qubits: {}".format(N_QUBITS))
print()
print("Final Results:")
print("  Best Val Accuracy: {:.2f}%".format(best_val_acc))
print("  Test Accuracy: {:.2f}%".format(test_acc))
print()
print("Saved Files:")
print("  - {}".format(SAVE_PATH))
print("  - hybrid_quantum_resnet_results.png")
print("="*60)