
import torch
import torch.nn as nn


# 1. Define the same MLP architecture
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


# 2. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 3. Create model
model = DigitRecognitionModel().to(device)

# 4. Load saved parameters
model.load_state_dict(
    torch.load(
        "models/digit_models.pth",
        map_location=device,
        weights_only=True
    )
)

# 5. Evaluation mode
model.eval()

print("Model loaded successfully!")

# 6. Test with one fake image
image = torch.rand(1, 1, 28, 28).to(device)

with torch.no_grad():
    output = model(image)

    predicted_digit = torch.argmax(output, dim=1)

print("Input shape:", image.shape)
print("Output shape:", output.shape)
print("Predicted digit:", predicted_digit.item())


