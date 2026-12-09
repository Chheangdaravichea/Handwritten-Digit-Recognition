
# Handwritten Digit Recognition — MLP Architecture

## 1. Overview

Our project uses a Multi-Layer Perceptron (MLP) neural network to classify handwritten digits from 0 to 9.

The network consists of an input layer, one hidden layer, and an output layer.

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["Input Image<br/>28 × 28 pixels"] 
    --> B["Flatten<br/>28 × 28 → 784 features"]

    B --> C["Input Layer<br/>784 neurons"]

    C --> D["Fully Connected Layer<br/>784 → 128"]

    D --> E["ReLU Activation"]

    E --> F["Hidden Layer<br/>128 neurons"]

    F --> G["Fully Connected Layer<br/>128 → 10"]

    G --> H["Output Layer<br/>10 logits"]

    H --> I["Predicted Digit<br/>0–9"]
```

## 3. Layer Explanation

| Component | Description |
|---|---|
| Input Image | A grayscale image of 28 × 28 pixels. |
| Flatten | Converts the 2D image into a 1D vector containing 784 values. |
| Input Layer | Receives 784 input features. |
| First Linear Layer | Transforms 784 input features into 128 neurons. |
| ReLU | Introduces non-linearity into the network. |
| Hidden Layer | Contains 128 neurons that learn patterns from the image. |
| Second Linear Layer | Maps 128 hidden features to 10 output values. |
| Output Layer | Produces 10 logits representing digits 0–9. |
| Prediction | Selects the digit with the highest logit. |

## 4. Model Configuration

- Input dimensions: 784
- Hidden dimensions: 128
- Output dimensions: 10
- Activation function: ReLU
- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 64
- Training epochs: 5

## 5. Mathematical Representation

The first layer:

h = ReLU(xW₁ + b₁)

The output layer:

z = hW₂ + b₂

Where:

- x = input image represented as 784 features.
- W₁, W₂ = trainable weight matrices.
- b₁, b₂ = bias vectors.
- h = hidden layer output.
- z = output logits for 10 digit classes.

The predicted digit is:

Prediction = argmax(z)

## 6. Summary

Our MLP receives a flattened image containing 784 pixel values, learns useful patterns through 128 hidden neurons, and produces 10 output logits to classify the handwritten digit.
