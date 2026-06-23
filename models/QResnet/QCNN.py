import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# --- 1. CONFIGURATION & DATA LOADER ---
BASE_PATH = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/"
n_qubits = 8  # QCNN typically works in powers of 2
batch_size = 32
epochs = 20
img_size = 32 # Smaller size for quantum simulation efficiency

class AppleLeafDataset(Dataset):
    def __init__(self, stage, transform=None):
        self.img_dir = os.path.join(BASE_PATH, stage, 'images')
        self.label_dir = os.path.join(BASE_PATH, stage, 'labels')
        self.images = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        self.transform = transform

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, os.path.splitext(self.images[idx])[0] + ".txt")
        image = Image.open(img_path).convert("RGB")
        if self.transform: image = self.transform(image)
        with open(label_path, 'r') as f:
            label = int(f.readline().split()[0])
        return image, label

transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_loader = DataLoader(AppleLeafDataset('train', transform), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(AppleLeafDataset('valid', transform), batch_size=batch_size)

# --- 2. QUANTUM CIRCUIT (QCNN) ---
dev = qml.device("default.qubit", wires=n_qubits)

def conv_unit(weights, wires):
    qml.RZ(weights[0], wires=wires[0])
    qml.RY(weights[1], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])

def pool_unit(weights, wires):
    qml.RZ(weights[0], wires=wires[1])
    qml.RY(weights[1], wires=wires[0])
    qml.CRZ(weights[2], wires=[wires[1], wires[0]])

@qml.qnode(dev, interface="torch")
def qcnn_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    # Quantum Convolution Layer
    conv_unit(weights[0:2], wires=[0, 1])
    conv_unit(weights[2:4], wires=[2, 3])
    conv_unit(weights[4:6], wires=[4, 5])
    conv_unit(weights[6:8], wires=[6, 7])
    # Quantum Pooling Layer
    pool_unit(weights[8:11], wires=[0, 1])
    pool_unit(weights[11:14], wires=[2, 3])
    pool_unit(weights[14:17], wires=[4, 5])
    pool_unit(weights[17:20], wires=[6, 7])
    return [qml.expval(qml.PauliZ(i)) for i in [0, 2, 4, 6]]

# --- 3. HYBRID MODEL ---
class HybridQCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.clayer_1 = nn.Sequential(nn.Flatten(), nn.Linear(3*img_size*img_size, n_qubits), nn.Tanh())
        self.q_params = nn.Parameter(torch.randn(20)) # Weights for conv/pool units
        self.clayer_2 = nn.Linear(4, 9) # 4 measured qubits to 9 classes

    def forward(self, x):
        x = self.clayer_1(x)
        q_out = torch.stack([torch.as_tensor(qcnn_circuit(i, self.q_params)) for i in x]).float()
        return self.clayer_2(q_out)

model = HybridQCNN()
optimizer = optim.Adam(model.parameters(), lr=0.002)
criterion = nn.CrossEntropyLoss()

# --- 4. TRAINING & PLOTTING ---
history = {'loss': [], 'val_acc': []}
for epoch in range(epochs):
    model.train()
    l_sum = 0
    for imgs, labels in train_loader:
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward(); optimizer.step()
        l_sum += loss.item()
    
    model.eval()
    correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            correct += (model(imgs).argmax(1) == labels).sum().item()
    
    acc = correct / len(val_loader.dataset)
    history['loss'].append(l_sum/len(train_loader))
    history['val_acc'].append(acc)
    print(f"Epoch {epoch+1}: Loss {history['loss'][-1]:.4f} | Acc {acc:.4f}")

# --- 5. RESULTS ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1); plt.plot(history['loss'], label='Loss'); plt.legend()
plt.subplot(1, 2, 2); plt.plot(history['val_acc'], label='Accuracy', color='g'); plt.legend()
plt.savefig('qcnn_performance.png')
torch.save(model.state_dict(), 'qcnn_apple_model.pth')
print("Model and graphs saved.")