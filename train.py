
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ==========================================
# 1. SELECT DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. DEFINE THE MLP MODEL
# ==========================================

class DigitRecognitionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)

        return x


# ==========================================
# 3. CREATE MODEL
# ==========================================

model = DigitRecognitionModel().to(device)

print("\n--- Model Information ---")
print(model)
print("Model device:", next(model.parameters()).device)


# ==========================================
# 4. PREPARE MNIST DATASET
# ==========================================

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# ==========================================
# 5. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# ==========================================
# 6. DEFINE LOSS FUNCTION
# ==========================================

criterion = nn.CrossEntropyLoss()


# ==========================================
# 7. DEFINE OPTIMIZER
# ==========================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==========================================
# 8. DISPLAY DATASET INFORMATION
# ==========================================

print("\n--- Dataset Information ---")

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)


# ==========================================
# 9. TRAINING CONFIGURATION
# ==========================================

num_epochs = 5

print("\n--- Training Configuration ---")
print("Epochs:", num_epochs)
print("Batch size:", train_loader.batch_size)
print("Optimizer: Adam")
print("Learning rate: 0.001")

print("Batch label shape:", labels.shape)