import os
import yaml
import torch
import torch.nn as nn
import pennylane as qml
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BASE_PATH = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/"
N_QUBITS = 8
N_QLAYERS = 2
BATCH_SIZE = 16
EPOCHS = 20
IMG_SIZE = 224 # Standard ViT input size

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. DATA LOADING (YOLO FORMAT) ---
class AppleLeafYOLO(Dataset):
    def __init__(self, stage, transform=None):
        self.img_dir = os.path.join(BASE_PATH, stage, 'images')
        self.label_dir = os.path.join(BASE_PATH, stage, 'labels')
        self.images = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        self.transform = transform

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        image = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        
        # Parse YOLO .txt label
        label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + ".txt")
        with open(label_path, 'r') as f:
            label = int(f.readline().split()[0])
            
        if self.transform: image = self.transform(image)
        return image, label

data_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_loader = DataLoader(AppleLeafYOLO('train', data_tf), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(AppleLeafYOLO('valid', data_tf), batch_size=BATCH_SIZE)

# --- 3. QUANTUM VQE FEATURE MAPPER ---
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch")
def vqe_circuit(inputs, weights):
    # VQE-style Feature Mapping
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    # Variational Ansatz (The "VQE" optimization part)
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# --- 4. HYBRID QViT MODEL ---
class HybridQViT(nn.Module):
    def __init__(self, n_classes=9):
        super().__init__()
        # Load ViT and replace head with Identity to get raw 768 features
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        self.vit.heads = nn.Identity() 
        
        for param in self.vit.parameters(): 
            param.requires_grad = False
        
        self.pre_quantum = nn.Linear(768, N_QUBITS)
        self.q_weights = nn.Parameter(0.01 * torch.randn(N_QLAYERS, N_QUBITS, 3))
        self.post_quantum = nn.Linear(N_QUBITS, n_classes)

    def forward(self, x):
        # Now outputs (batch, 768)
        x = self.vit(x) 
        x = torch.tanh(self.pre_quantum(x)) * torch.pi 
        # Apply quantum circuit
        q_out = torch.stack([torch.as_tensor(vqe_circuit(i, self.q_weights)) for i in x]).to(device)
        return self.post_quantum(q_out.float())

model = HybridQViT().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# --- 5. TRAINING AND ANALYTICS ---
history = {'loss': [], 'val_acc': []}

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(imgs)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation
    model.eval()
    correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            correct += (model(imgs).argmax(1) == labels).sum().item()
    
    acc = correct / len(val_loader.dataset)
    history['loss'].append(total_loss/len(train_loader))
    history['val_acc'].append(acc)
    print(f"Loss: {history['loss'][-1]:.4f} | Val Acc: {acc:.4f}")

# --- 6. PLOT & DOWNLOAD RESULTS ---
def save_performance():
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], label='Training Loss', color='crimson')
    plt.title('Loss Curve'); plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Validation Acc', color='teal')
    plt.title('Accuracy Curve'); plt.legend()
    
    plt.savefig('qvit_performance.png')
    torch.save(model.state_dict(), 'hybrid_qvit_model.pth')
    print("Files saved: qvit_performance.png, hybrid_qvit_model.pth")

save_performance()