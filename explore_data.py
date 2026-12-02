
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Convert images into PyTorch tensors
transform = transforms.ToTensor()

# Download MNIST training dataset
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=64,
    shuffle=True
)

# Display dataset information
print("Number of training images:", len(train_dataset))

# Get the first image and its label
image, label = train_dataset[0]

images, labels = next(iter(train_loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

print("First image label:", labels[0].item())

print("Image shape:", image.shape)
print("Label:", label)

print("\nPixel values:")
print(image[0])

print("\nMinimum pixel value:", image.min().item())
print("Maximum pixel value:", image.max().item())



# Display the image
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()

print("\n--- Tensor Information ---")

print("Data type:", image.dtype)
print("Number of dimensions:", image.ndim)
print("Total pixels:", image.numel())
print("Device:", image.device)
