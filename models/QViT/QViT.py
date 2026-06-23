import os
import yaml
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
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
BATCH_SIZE = 16  # Reduced batch size for Quantum simulation overhead
EPOCHS = 20     # Quantum converges differently, often needing fewer epochs
LR = 0.001      # Slightly higher LR for hybrid models
N_QUBITS = 8     # Number of Qubits in the dense layer
N_LAYERS = 4     # Depth of the quantum circuit
NUM_CLASSES = 9
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"?? Device: {DEVICE} | Quantum Backend: PennyLane default.qubit")

# ==================== 1. DATASET LOADER (ROBOFLOW/YOLO) ====================
class YoloQuantumDataset(Dataset):
    def __init__(self, yaml_path, split='train', transform=None):
        self.transform = transform
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        self.class_names = config['names']
        
        # Path Resolution Logic
        base_dir = Path(yaml_path).parent.resolve()
        rel_path = config.get(split)
        
        path_a = (base_dir / rel_path).resolve()
        clean_rel = rel_path.replace('../', '').replace('./', '')
        path_b = (base_dir / clean_rel).resolve()
        
        if path_a.exists(): self.img_dir = path_a
        elif path_b.exists(): self.img_dir = path_b
        else: raise FileNotFoundError(f"Missing {split} folder at {path_a} or {path_b}")

        self.img_files = list(self.img_dir.glob("*.jpg")) + \
                         list(self.img_dir.glob("*.png")) + \
                         list(self.img_dir.glob("*.jpeg"))

        if not self.img_files: raise ValueError(f"Empty folder: {self.img_dir}")
        print(f"? Loaded {len(self.img_files)} images for {split}")

    def __len__(self): return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Label Parsing
        label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        class_id = 0
        if label_path.exists():
            with open(label_path, "r") as f:
                line = f.readline().strip().split()
                if line: class_id = int(line[0])
        
        if self.transform: image = self.transform(image)
        return image, class_id

# ==================== 2. TRANSFORMS ====================
stats = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Standard ViT Norm

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

# ==================== 3. QUANTUM CIRCUIT DEFINITION ====================
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Encoding: Map classical features (amplitudes) to quantum state
    # We use AngleEmbedding as it is robust for vision features
    qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS))
    
    # Variational Layer: The "Learnable" Quantum Dense Part
    # StronglyEntanglingLayers creates dense correlations between qubits
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    
    # Measurement: Expectation values used as features for final class mapping
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# ==================== 4. HYBRID QUANTUM-ViT MODEL ====================
class HybridQuantumViT(nn.Module):
    def __init__(self, n_classes, n_qubits, n_layers):
        super().__init__()
        
        # A. Classical Backbone (ViT-B/16)
        print("???  Initializing Classical ViT-B/16 Backbone...")
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        
        # Freeze backbone to speed up training & focus on quantum layer
        for param in self.vit.parameters():
            param.requires_grad = False
            
        # Remove original head
        self.vit.heads = nn.Identity()
        
        # B. Quantum Dense Block
        # 1. Compress ViT features (768) down to N_QUBITS
        self.pre_quantum = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, n_qubits),
            nn.Tanh() # Tanh squash outputs to [-1, 1] for AngleEmbedding
        )
        
        # 2. Quantum Neural Network Layer
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        
        # 3. Final Classification Projection
        self.post_quantum = nn.Linear(n_qubits, n_classes)

    def forward(self, x):
        # 1. Classical Feature Extraction
        x = self.vit(x)  # [Batch, 768]
        
        # 2. Pre-processing for Quantum Circuit
        x_q_in = self.pre_quantum(x) * torch.pi # Scale to [-pi, pi]
        
        # 3. Quantum Processing
        x_q_out = self.q_layer(x_q_in)
        
        # 4. Final Prediction
        x_out = self.post_quantum(x_q_out.float())
        return x_out

# ==================== 5. TRAINING ENGINE ====================
def train_hybrid_model():
    # Load Data
    train_ds = YoloQuantumDataset(YAML_PATH, 'train', train_tf)
    val_ds = YoloQuantumDataset(YAML_PATH, 'val', val_tf)
    test_ds = YoloQuantumDataset(YAML_PATH, 'test', val_tf)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0) # workers=0 for quantum safety
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Init Model
    model = HybridQuantumViT(NUM_CLASSES, N_QUBITS, N_LAYERS).to(DEVICE)
    
    # Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0.0

    print("\n??  Starting Hybrid Quantum Training...")
    for epoch in range(EPOCHS):
        # --- Train ---
        model.train()
        t_loss, correct, total = 0.0, 0, 0
        
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            X, y = X.to(DEVICE), y.to(DEVICE)
            
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            t_loss += loss.item() * X.size(0)
            _, pred = out.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
            
        # --- Validate ---
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                v_loss += criterion(out, y).item() * X.size(0)
                _, pred = out.max(1)
                v_correct += pred.eq(y).sum().item()
                v_total += y.size(0)
        
        # Record Stats
        t_loss, t_acc = t_loss/total, 100*correct/total
        v_loss, v_acc = v_loss/v_total, 100*v_correct/v_total
        
        scheduler.step()
        
        print(f"   Train: Loss {t_loss:.4f} Acc {t_acc:.2f}% | Val: Loss {v_loss:.4f} Acc {v_acc:.2f}%")
        
        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss); history['val_acc'].append(v_acc)
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), "quantum_vit_best.pth")

    return model, history, test_loader, train_ds.class_names

# ==================== 6. RESULTS & VISUALIZATION ====================
if __name__ == "__main__":
    try:
        model, history, test_loader, class_names = train_hybrid_model()
        
        # Test Evaluation
        print("\n?? Evaluating on Test Set...")
        model.load_state_dict(torch.load("quantum_vit_best.pth"))
        model.eval()
        
        y_true, y_pred = [], []
        with torch.no_grad():
            for X, y in tqdm(test_loader):
                X = X.to(DEVICE)
                out = model(X)
                _, pred = out.max(1)
                y_true.extend(y.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())

        # Classification Report
        print("\n" + "="*40)
        print("QUANTUM-ViT CLASSIFICATION REPORT")
        print("="*40)
        print(classification_report(y_true, y_pred, target_names=class_names))

        # Visualization
        plt.figure(figsize=(15, 5))
        
        # Accuracy
        plt.subplot(1, 3, 1)
        plt.plot(history['train_acc'], label='Train')
        plt.plot(history['val_acc'], label='Val')
        plt.title('Quantum-ViT Accuracy')
        plt.xlabel('Epoch'); plt.ylabel('Accuracy (%)'); plt.legend()
        
        # Loss
        plt.subplot(1, 3, 2)
        plt.plot(history['train_loss'], label='Train')
        plt.plot(history['val_loss'], label='Val')
        plt.title('Quantum-ViT Loss')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
        
        # Confusion Matrix 
        plt.subplot(1, 3, 3)
        sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Purples',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        
        plt.tight_layout()
        plt.savefig('quantum_vit_results.png')
        print("\n? Results saved to 'quantum_vit_results.png'")
        print("?? Best Model: 'quantum_vit_best.pth'")
        plt.show()

    except Exception as e:
        print(f"\n? Error detected: {e}")