# MLP Architecture — Handwritten Digit Recognition

## 1. Overview

This project uses a **Multi-Layer Perceptron (MLP)**, a type of feedforward neural network, to recognize handwritten digits from 0 to 9.

The model is trained using the MNIST dataset, which contains grayscale images of handwritten digits.

Each input image has a resolution of 28 × 28 pixels. The MLP learns patterns from these images and predicts which digit an input image represents.

## 2. Model Architecture

The neural network consists of three main stages:

1. Input Layer
2. Hidden Layer
3. Output Layer

### Architecture Flow

```text
          Input Image
           28 × 28
               |
               v
            Flatten
          784 Features
               |
               v
          Input Layer
           784 Units
               |
               v
        Fully Connected
         Linear(784, 128)
               |
               v
        ReLU Activation
               |
               v
          Hidden Layer
           128 Neurons
               |
               v
        Fully Connected
         Linear(128, 10)
               |
               v
          Output Layer
            10 Logits
               |
               v
             Softmax
         10 Probabilities
               |
               v
             Argmax
               |
               v
          Predicted Digit
              (0–9)
```

## 3. Explanation of Each Layer

### 3.1 Input Layer

The input layer receives a grayscale image of a handwritten digit.

- Original image size: 28 × 28 pixels.
- Each pixel represents a grayscale intensity.
- Pixel values are converted into the range [0, 1].
- The Flatten operation converts the 2D image into a 1D vector.

**Calculation:**

`28 × 28 = 784`

Therefore, each image becomes a vector containing 784 numerical features.

### 3.2 Hidden Layer

The hidden layer contains 128 neurons.

Each neuron receives information from all 784 input features and calculates an activation value using weights and a bias.

**Step 1 — Linear Transformation**

`u = x * W1 + b1`

**Step 2 — ReLU Activation**

`h = ReLU(u)`

**ReLU Function:**

`ReLU(x) = max(0, x)`

Where:

- `x`: Input vector containing 784 features.
- `W1`: Weight matrix with dimensions 784 × 128.
- `b1`: Bias vector containing 128 values.
- `u`: Result of the linear transformation.
- `h`: Hidden layer output containing 128 activations.

**Purpose of ReLU:**

ReLU introduces non-linearity into the neural network. This allows the model to learn more complex patterns from handwritten digit images.

### 3.3 Output Layer

The output layer contains 10 neurons, representing the ten possible digit classes:

`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`

Each output neuron produces a raw score called a **logit**.

**Linear Transformation:**

`z = h * W2 + b2`

Where:

- `h`: Hidden layer output containing 128 activations.
- `W2`: Weight matrix with dimensions 128 × 10.
- `b2`: Bias vector containing 10 values.
- `z`: Output vector containing 10 logits.

Each logit represents the model's raw score for one digit class.

## 4. Softmax and Prediction

The output layer produces 10 logits, not probabilities.

During prediction, Softmax converts these logits into probabilities.

**Softmax Formula:**

`p[i] = exp(z[i]) / sum(exp(z[j]))`

Where:

- `z[i]`: Logit for digit class i.
- `p[i]`: Predicted probability for digit class i.
- `exp()`: Exponential function.
- `j`: Iterates through all 10 digit classes (0–9).

The sum of all 10 probabilities equals 1.

**Predicted Digit:**

`prediction = argmax(p)`

The `argmax()` function selects the index of the highest probability.

**Confidence Score:**

`confidence = max(p) * 100%`

The confidence score represents the highest predicted probability as a percentage.

**Important Note:**

Softmax is applied during prediction in `predict.py`. It is not a separate trainable layer in the model's `forward()` method.

## 5. Complete Forward Propagation

Forward propagation is the process of passing input data through the neural network to produce a prediction.

The complete process is:

**Step 1 — Flatten the Image**

`x = Flatten(input_image)`

Converts the 28 × 28 image into 784 features.

**Step 2 — Hidden Layer**

`u = x * W1 + b1`

`h = ReLU(u)`

Calculates 128 hidden-layer activations.

**Step 3 — Output Layer**

`z = h * W2 + b2`

Produces 10 raw logits.

**Step 4 — Softmax**

`p = Softmax(z)`

Converts the logits into 10 probabilities.

**Step 5 — Final Prediction**

`prediction = argmax(p)`

Selects the digit class with the highest probability.

### Forward Propagation Diagram

```text
Input Image (28 × 28)
        |
        v
Flatten (784 Features)
        |
        v
u = x * W1 + b1
        |
        v
h = ReLU(u)
        |
        v
z = h * W2 + b2
        |
        v
p = Softmax(z)
        |
        v
prediction = argmax(p)
        |
        v
Predicted Digit (0–9)
```

## 6. PyTorch Implementation

The MLP architecture is implemented using PyTorch.

```python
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
```

### Explanation of the Code

| Code | Purpose |
|---|---|
| `nn.Flatten()` | Converts the image into 784 features. |
| `nn.Linear(784, 128)` | Connects 784 input features to 128 neurons. |
| `nn.ReLU()` | Applies the ReLU activation function. |
| `nn.Linear(128, 10)` | Produces 10 output logits. |
| `return x` | Returns the raw logits. |

**Why does the forward method return logits instead of probabilities?**

The model returns raw logits because PyTorch's `CrossEntropyLoss` expects logits during training. During inference, Softmax is applied separately to calculate probabilities.

## 7. Model Parameters

The MLP contains two fully connected layers.

### First Fully Connected Layer

`784 * 128 + 128 = 100,480`

- 100,352 weights.
- 128 bias values.

### Second Fully Connected Layer

`128 * 10 + 10 = 1,290`

- 1,280 weights.
- 10 bias values.

### Total Trainable Parameters

`100,480 + 1,290 = 101,770`

Therefore, the model contains **101,770 trainable parameters**.

## 8. Model Configuration Summary

| Component | Configuration |
|---|---|
| Model | Multi-Layer Perceptron (MLP) |
| Dataset | MNIST |
| Input image | 28 × 28 grayscale |
| Input features | 784 |
| Hidden neurons | 128 |
| Hidden activation | ReLU |
| Output neurons | 10 |
| Output values | Logits |
| Probability function | Softmax |
| Prediction method | Argmax |
| Total parameters | 101,770 |

## 9. Final Summary

The MLP recognizes handwritten digits through a sequence of mathematical operations.

1. The input image is converted into 784 numerical features.
2. The hidden layer processes these features using a linear transformation and ReLU activation.
3. The output layer generates 10 logits representing the possible digit classes.
4. Softmax converts the logits into probabilities.
5. Argmax selects the digit with the highest probability.

The final result is a predicted handwritten digit from 0 to 9, together with its confidence score.

**The main purpose of the MLP is to learn the relationship between pixel patterns and digit classes through training.**
