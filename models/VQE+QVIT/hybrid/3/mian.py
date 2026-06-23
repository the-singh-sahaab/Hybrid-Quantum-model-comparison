# -*- coding: utf-8 -*-
import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pennylane as qml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

torch.backends.cudnn.benchmark = True

# ==================== CONFIGURATION ====================
YAML_PATH     = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appledata/data.yaml"
BATCH_SIZE    = 16
EPOCHS        = 80
PATIENCE      = 30
LR_QUANTUM    = 5e-3
LR_BACKBONE   = 1e-4
WD_QUANTUM    = 1e-3        # [CHANGED v6] strong WD on head/quantum/bypass
WD_BACKBONE   = 1e-4
N_QUBITS      = 10
N_LAYERS      = 8
NUM_CLASSES   = 9
IMG_SIZE      = 224
VQE_STEPS     = 500
VQE_LR        = 0.05
VQE_SAMPLES   = 512
LABEL_SMOOTH  = 0.1
EMA_DECAY     = 0.999
SWA_START     = 30          # [CHANGED v6] start averaging weights here
MIXUP_ALPHA   = 0.1         # [CHANGED v6] very weak mixup

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: " + str(DEVICE))

# ==================== DATASET ====================
class YoloQuantumDataset(Dataset):
    def __init__(self, yaml_path, split='train', transform=None):
        self.transform = transform
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        self.class_names = config['names']
        base_dir = Path(yaml_path).parent.resolve()
        rel_path = config.get(split)
        path_a   = (base_dir / rel_path).resolve()
        clean    = rel_path.replace('../', '').replace('./', '')
        path_b   = (base_dir / clean).resolve()
        if   path_a.exists(): self.img_dir = path_a
        elif path_b.exists(): self.img_dir = path_b
        else: raise FileNotFoundError("Missing " + split + " at " + str(path_a))
        self.img_files = (list(self.img_dir.glob("*.jpg")) +
                          list(self.img_dir.glob("*.png")) +
                          list(self.img_dir.glob("*.jpeg")))
        if not self.img_files:
            raise ValueError("Empty folder: " + str(self.img_dir))
        print("Loaded " + str(len(self.img_files)) + " images [" + split + "]")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path   = self.img_files[idx]
        image      = Image.open(img_path).convert("RGB")
        label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        class_id   = 0
        if label_path.exists():
            with open(label_path) as f:
                line = f.readline().strip().split()
                if line:
                    class_id = int(line[0])
        if self.transform:
            image = self.transform(image)
        return image, class_id

# ==================== TRANSFORMS ====================
stats = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.88, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),                    # [CHANGED v6] stronger rotation
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.3, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.15, 0.15)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),  # [CHANGED v6]
    transforms.RandomGrayscale(p=0.05),                       # [CHANGED v6]
    transforms.ToTensor(),
    transforms.Normalize(*stats),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

# ==================== QUANTUM DEVICES ====================
dev_vqe  = qml.device("default.qubit", wires=N_QUBITS)
dev_main = qml.device("default.qubit", wires=N_QUBITS)

# ==================== BUILD HAMILTONIAN ====================
def build_data_hamiltonian(features, n_qubits):
    features = features - features.mean(axis=0)
    cov      = np.cov(features.T)
    cov      = cov / (np.abs(cov).max() + 1e-8)
    coeffs, ops = [], []

    for i in range(n_qubits):
        coeffs.append(float(cov[i, i]))
        ops.append(qml.PauliZ(i))

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if abs(cov[i, j]) > 1e-4:
                coeffs.append(float(cov[i, j]))
                ops.append(qml.PauliZ(i) @ qml.PauliZ(j))

    n_local    = n_qubits
    n_twoqubit = len(coeffs) - n_local
    print("Hamiltonian: " + str(len(coeffs)) + " terms (" +
          str(n_local) + " local + " + str(n_twoqubit) + " two-qubit)")
    return qml.Hamiltonian(coeffs, ops)

# ==================== VQE PRE-TRAINING ====================
def run_vqe_pretraining(train_dataset, vit_backbone, pre_quantum_mlp):
    print("=" * 50)
    print("PHASE 1 - VQE PRE-TRAINING")
    print("=" * 50)

    vit_backbone.eval()
    pre_quantum_mlp.eval()

    indices = np.random.choice(
        len(train_dataset),
        min(VQE_SAMPLES, len(train_dataset)),
        replace=False
    )
    subset = torch.utils.data.Subset(train_dataset, indices)
    loader = DataLoader(subset, batch_size=32, shuffle=False, num_workers=0)

    all_features = []
    with torch.no_grad():
        for X, _ in tqdm(loader, desc="Extracting VQE features"):
            X  = X.to(DEVICE)
            f  = vit_backbone(X)
            fq = pre_quantum_mlp(f) * torch.pi
            all_features.append(fq.cpu().numpy())

    features_np = np.concatenate(all_features, axis=0)
    print("Feature matrix shape: " + str(features_np.shape))

    H = build_data_hamiltonian(features_np, N_QUBITS)

    weight_shape = (N_LAYERS, N_QUBITS, 3)

    @qml.qnode(dev_vqe, interface="torch", diff_method="backprop")
    def vqe_circuit(weights):
        qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        return qml.expval(H)

    theta = torch.nn.Parameter(
        torch.randn(*weight_shape, dtype=torch.float64) * 0.1
    )
    opt = torch.optim.Adam([theta], lr=VQE_LR)

    print("Running VQE for " + str(VQE_STEPS) + " steps...")
    vqe_history = []
    for step in range(VQE_STEPS):
        opt.zero_grad()
        energy = vqe_circuit(theta)
        energy.backward()
        opt.step()
        vqe_history.append(energy.item())
        if (step + 1) % 50 == 0:
            print("  Step " + str(step + 1) + "/" + str(VQE_STEPS) +
                  "  Energy = " + str(round(energy.item(), 6)))

    plt.figure(figsize=(7, 3))
    plt.plot(vqe_history, color='mediumpurple', linewidth=1.5)
    plt.xlabel("VQE Step")
    plt.ylabel("Energy <H>")
    plt.title("VQE Pre-training Convergence")
    plt.tight_layout()
    plt.savefig("vqe_convergence.png", dpi=150)
    plt.close()
    print("VQE convergence plot saved to vqe_convergence.png")

    optimal_weights = theta.detach().float()
    print("Optimal weights shape: " + str(optimal_weights.shape))
    print("Phase 1 complete.")
    return optimal_weights

# ==================== QUANTUM CIRCUIT ====================
@qml.qnode(dev_main, interface="torch", diff_method="backprop")
def rich_quantum_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation='Y')
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    local_x = [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]
    local_y = [qml.expval(qml.PauliY(i)) for i in range(N_QUBITS)]
    local_z = [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    zz_corr = [qml.expval(qml.PauliZ(i) @ qml.PauliZ(j))
               for i in range(N_QUBITS) for j in range(i + 1, N_QUBITS)]
    return local_x + local_y + local_z + zz_corr

# ==================== EMA HELPER ====================
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data

    def apply_shadow(self, model):
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]

# ==================== MIXUP HELPER ====================
def mixup_data(x, y, alpha=0.1):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    return mixed_x, y, y[index], lam

# ==================== HYBRID MODEL ====================
class HybridVQEQViT(nn.Module):
    def __init__(self, n_classes, n_qubits, n_layers, vqe_weights=None):
        super().__init__()

        print("Loading ViT-B/16...")
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        for p in self.vit.parameters():
            p.requires_grad = False
        for block in self.vit.encoder.layers[-6:]:
            for p in block.parameters():
                p.requires_grad = True
        self.vit.heads = nn.Identity()

        self.pre_quantum = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_qubits),
            nn.Tanh()
        )

        self.classical_bypass = nn.Sequential(
            nn.Linear(768, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(rich_quantum_circuit, weight_shapes)

        if vqe_weights is not None:
            with torch.no_grad():
                self.q_layer.weights.copy_(vqe_weights)
            print("VQE weights loaded into quantum layer")
        else:
            print("WARNING: No VQE weights - using random init")

        # [CHANGED v6] Narrower head with heavier dropout
        quantum_out_dim = n_qubits * 3 + (n_qubits * (n_qubits - 1) // 2)
        self.post_quantum = nn.Sequential(
            nn.Linear(quantum_out_dim + 128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        x_vit = self.vit(x)
        x_vit = F.dropout(x_vit, p=0.15, training=self.training)  # [CHANGED v6]
        x_q   = self.pre_quantum(x_vit) * torch.pi
        x_q_out = self.q_layer(x_q)
        x_cls = self.classical_bypass(x_vit)
        combined = torch.cat([x_q_out, x_cls], dim=-1)
        return self.post_quantum(combined)

# ==================== TRAINING ====================
def train_model(model, train_loader, val_loader, epochs):
    backbone_params = [p for n, p in model.named_parameters()
                       if 'vit' in n and p.requires_grad]
    other_params    = [p for n, p in model.named_parameters()
                       if 'vit' not in n and p.requires_grad]

    # [CHANGED v6] Strong WD on quantum/head/bypass
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WD_BACKBONE},
        {'params': other_params,    'lr': LR_QUANTUM,  'weight_decay': WD_QUANTUM}
    ])

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=15, T_mult=2
    )

    ema = EMA(model, decay=EMA_DECAY)

    # [CHANGED v6] SWA state
    swa_shadow = None
    swa_count  = 0

    history  = {'train_loss': [], 'train_acc': [],
                'val_loss':   [], 'val_acc':   []}
    best_ema_acc = 0.0
    patience_counter = 0

    print("=" * 50)
    print("PHASE 2 - QViT FINE-TUNING")
    print("=" * 50)

    for epoch in range(epochs):
        model.train()
        t_loss, correct, total = 0.0, 0, 0

        for X, y in tqdm(train_loader, desc="Epoch " + str(epoch + 1) + "/" + str(epochs)):
            X, y = X.to(DEVICE), y.to(DEVICE)

            # [CHANGED v6] Weak mixup, 30 % probability
            if np.random.rand() < 0.3:
                X, y_a, y_b, lam = mixup_data(X, y, alpha=MIXUP_ALPHA)
                optimizer.zero_grad()
                out = model(X)
                loss = lam * criterion(out, y_a) + (1.0 - lam) * criterion(out, y_b)
            else:
                optimizer.zero_grad()
                out = model(X)
                loss = criterion(out, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # [CHANGED v6]
            optimizer.step()
            ema.update(model)

            # [CHANGED v6] Update SWA running mean
            if epoch >= SWA_START:
                if swa_shadow is None:
                    swa_shadow = {}
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            swa_shadow[name] = param.data.clone()
                else:
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            swa_shadow[name] = (swa_shadow[name] * swa_count + param.data) / (swa_count + 1)
                swa_count += 1

            t_loss  += loss.item() * X.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total   += y.size(0)

        # Validation on EMA model
        ema.apply_shadow(model)
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y  = X.to(DEVICE), y.to(DEVICE)
                out   = model(X)
                v_loss    += F.cross_entropy(out, y).item() * X.size(0)
                v_correct += (out.argmax(1) == y).sum().item()
                v_total   += y.size(0)
        ema.restore(model)

        t_acc = 100.0 * correct   / total
        v_acc = 100.0 * v_correct / v_total
        scheduler.step()

        history['train_loss'].append(t_loss / total)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss / v_total)
        history['val_acc'].append(v_acc)

        print("Epoch " + str(epoch + 1) +
              " | Train: " + str(round(t_acc, 2)) + "%" +
              " | Val: "   + str(round(v_acc, 2)) + "%" +
              " | Loss T:" + str(round(t_loss / total, 4)) +
              " V:"        + str(round(v_loss / v_total, 4)))

        if v_acc > best_ema_acc:
            best_ema_acc = v_acc
            patience_counter = 0
            torch.save(model.state_dict(), "vqe_qvit_best.pth")
            torch.save(ema.shadow, "vqe_qvit_best_ema.pth")
            if swa_shadow is not None:
                torch.save(swa_shadow, "vqe_qvit_best_swa.pth")
            print("  Best EMA model saved (val=" + str(round(v_acc, 2)) + "%)")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    return history, ema, swa_shadow

# ==================== EVALUATION WITH TTA ====================
def tta_inference(model, X):
    probs = torch.softmax(model(X), dim=1)
    probs += torch.softmax(model(torch.flip(X, dims=[3])), dim=1)
    probs += torch.softmax(model(torch.flip(X, dims=[2])), dim=1)
    probs += torch.softmax(model(torch.flip(torch.flip(X, dims=[3]), dims=[2])), dim=1)
    probs += torch.softmax(model(torch.rot90(X, k=1, dims=[2, 3])), dim=1)
    return probs / 5.0

def evaluate_and_plot(model, test_loader, class_names, history, ema, swa_shadow):
    print("Loading best checkpoint...")
    model.load_state_dict(torch.load("vqe_qvit_best.pth"))

    # --- EMA evaluation ---
    ema.apply_shadow(model)
    model.eval()
    y_true, y_pred_ema = [], []
    with torch.no_grad():
        for X, y in tqdm(test_loader, desc="Testing EMA"):
            X = X.to(DEVICE)
            probs = tta_inference(model, X)
            y_pred_ema.extend(probs.argmax(1).cpu().numpy())
            y_true.extend(y.numpy())
    ema.restore(model)

    print("=" * 50)
    print("EMA CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_true, y_pred_ema, target_names=class_names, digits=4))

    # --- SWA evaluation ---
    if swa_shadow is not None:
        # backup current weights
        backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                backup[name] = param.data.clone()
                param.data = swa_shadow[name]

        y_pred_swa = []
        with torch.no_grad():
            for X, y in tqdm(test_loader, desc="Testing SWA"):
                X = X.to(DEVICE)
                probs = tta_inference(model, X)
                y_pred_swa.extend(probs.argmax(1).cpu().numpy())

        # restore
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = backup[name]

        print("=" * 50)
        print("SWA CLASSIFICATION REPORT")
        print("=" * 50)
        print(classification_report(y_true, y_pred_swa, target_names=class_names, digits=4))

    # Plotting (use EMA results for the figure)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("VQE-Pretrained Hybrid QViT (v6)", fontsize=14)

    axes[0].plot(history['train_acc'],  label='Train', color='steelblue')
    axes[0].plot(history['val_acc'],    label='Val',   color='darkorange')
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()

    axes[1].plot(history['train_loss'], label='Train', color='steelblue')
    axes[1].plot(history['val_loss'],   label='Val',   color='darkorange')
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CrossEntropy")
    axes[1].legend()

    cm = confusion_matrix(y_true, y_pred_ema)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[2])
    axes[2].set_title("Confusion Matrix (EMA)")
    axes[2].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig("vqe_qvit_results.png", dpi=150)
    print("Results saved to vqe_qvit_results.png")
    plt.show()

# ==================== MAIN ====================
if __name__ == "__main__":
    train_ds    = YoloQuantumDataset(YAML_PATH, 'train', train_tf)
    val_ds      = YoloQuantumDataset(YAML_PATH, 'val',   val_tf)
    test_ds     = YoloQuantumDataset(YAML_PATH, 'test',  val_tf)
    class_names = train_ds.class_names

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    vit_for_vqe = models.vit_b_16(
        weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    vit_for_vqe.heads = nn.Identity()
    vit_for_vqe = vit_for_vqe.to(DEVICE)

    pre_q_mlp = nn.Sequential(
        nn.Linear(768, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(512, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, N_QUBITS),
        nn.Tanh()
    ).to(DEVICE)

    vqe_weights = run_vqe_pretraining(train_ds, vit_for_vqe, pre_q_mlp)
    torch.save(vqe_weights, "vqe_optimal_weights.pt")
    print("VQE weights saved to vqe_optimal_weights.pt")

    model = HybridVQEQViT(
        NUM_CLASSES, N_QUBITS, N_LAYERS,
        vqe_weights=vqe_weights
    ).to(DEVICE)

    history, ema, swa_shadow = train_model(model, train_loader, val_loader, EPOCHS)
    evaluate_and_plot(model, test_loader, class_names, history, ema, swa_shadow)
    print("Done. Best EMA model saved to vqe_qvit_best.pth + vqe_qvit_best_ema.pth")