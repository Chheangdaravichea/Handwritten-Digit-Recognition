
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = os.path.join(
    "models",
    "digit_models.pth"
)


# ==========================================
# 2. MLP MODEL ARCHITECTURE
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
# 3. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = DigitRecognitionModel().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ==========================================
# 4. PREPROCESS DRAWING
# ==========================================

def preprocess_drawing(canvas_image):

    # Convert canvas image to grayscale
    image = Image.fromarray(
        canvas_image.astype("uint8")
    ).convert("L")

    image_array = np.array(image)

    # Find handwritten digit boundaries
    ys, xs = np.where(image_array > 20)

    if len(xs) == 0 or len(ys) == 0:
        return None

    # Crop unnecessary black space
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    cropped = image.crop((
        x_min,
        y_min,
        x_max + 1,
        y_max + 1
    ))

    # Resize while preserving proportions
    width, height = cropped.size

    scale = 20.0 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    digit = cropped.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Place digit on 28x28 black background
    canvas = Image.new("L", (28, 28), 0)

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas.paste(digit, (x_offset, y_offset))

    # Calculate center of mass
    array = np.array(canvas, dtype=np.float32)

    total_mass = array.sum()

    if total_mass == 0:
        return None

    y_grid, x_grid = np.indices(array.shape)

    center_x = (x_grid * array).sum() / total_mass
    center_y = (y_grid * array).sum() / total_mass

    # Move digit toward image center
    shift_x = round(13.5 - center_x)
    shift_y = round(13.5 - center_y)

    centered = np.zeros((28, 28), dtype=np.float32)

    src_x_start = max(0, -shift_x)
    src_x_end = min(28, 28 - shift_x)

    src_y_start = max(0, -shift_y)
    src_y_end = min(28, 28 - shift_y)

    dst_x_start = max(0, shift_x)
    dst_x_end = min(28, 28 + shift_x)

    dst_y_start = max(0, shift_y)
    dst_y_end = min(28, 28 + shift_y)

    centered[
        dst_y_start:dst_y_end,
        dst_x_start:dst_x_end
    ] = array[
        src_y_start:src_y_end,
        src_x_start:src_x_end
    ]

    # Normalize pixel values to [0, 1]
    centered = centered / 255.0

    # Convert to PyTorch tensor
    image_tensor = torch.from_numpy(centered).float()

    # Add batch and channel dimensions
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)

    return image_tensor.to(DEVICE)


# ==========================================
# 5. PREDICT DIGIT
# ==========================================

def predict_digit(canvas_image, model):

    input_tensor = preprocess_drawing(canvas_image)

    if input_tensor is None:
        return None

    with torch.inference_mode():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_digit = torch.max(
            probabilities,
            dim=1
        )

    return {
        "input_tensor": input_tensor,
        "predicted_digit": predicted_digit.item(),
        "confidence": confidence.item() * 100,
        "probabilities": probabilities[0].cpu().numpy()
    }
