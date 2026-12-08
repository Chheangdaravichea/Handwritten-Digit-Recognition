
import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 64
NUM_EPOCHS = 5
LEARNING_RATE = 0.001

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "digit_models.pth")


# ==========================================
# 2. SELECT DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 3. DEFINE THE MLP MODEL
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
# 4. LOAD MNIST DATASET
# ==========================================

def load_data():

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

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\n--- Dataset Information ---")
    print("Training images:", len(train_dataset))
    print("Testing images:", len(test_dataset))

    return train_loader, test_loader


# ==========================================
# 5. TRAIN THE MODEL
# ==========================================

def train_model(model, train_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)

    return average_loss


# ==========================================
# 6. EVALUATE THE MODEL
# ==========================================

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predicted = outputs.argmax(dim=1)

            correct += (predicted == labels).sum().item()

            total += labels.size(0)

    accuracy = 100 * correct / total

    return correct, total, accuracy


# ==========================================
# 7. MAIN TRAINING PROCESS
# ==========================================

def main():

    # Create models directory if it does not exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load dataset
    train_loader, test_loader = load_data()

    # Create model
    model = DigitRecognitionModel().to(device)

    print("\n--- Model Architecture ---")
    print(model)

    # Define loss function
    criterion = nn.CrossEntropyLoss()

    # Define optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\n--- Training Configuration ---")
    print("Epochs:", NUM_EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Optimizer: Adam")
    print("Learning rate:", LEARNING_RATE)

    # Start training
    print("\n--- Start Training ---")

    for epoch in range(NUM_EPOCHS):

        average_loss = train_model(
            model,
            train_loader,
            criterion,
            optimizer
        )

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}], "
            f"Loss: {average_loss:.4f}"
        )

    # Evaluate trained model
    correct, total, accuracy = evaluate_model(
        model,
        test_loader
    )

    print("\n--- Model Evaluation ---")
    print("Correct predictions:", correct)
    print("Total predictions:", total)
    print(f"Test Accuracy: {accuracy:.2f}%")

    # Save trained model
    torch.save(model.state_dict(), MODEL_PATH)

    print("\n--- Model Saving ---")
    print("Model saved successfully!")
    print("Saved path:", MODEL_PATH)


# ==========================================
# 8. RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
