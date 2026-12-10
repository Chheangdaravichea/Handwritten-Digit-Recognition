# 🔢 Handwritten Digit Recognition using MLP

An end-to-end Machine Learning project that recognizes handwritten digits (0–9) using a **Multilayer Perceptron (MLP)** neural network trained on the MNIST dataset.

The project includes model training, evaluation, prediction, and an interactive web application built with Streamlit.

<p align="center">
  <img src="images/prediction_results.png" alt="Handwritten Digit Recognition Results" width="700">
</p>

## 🚀 Live Demo

**DigitIQ — AI-Powered Handwritten Digit Recognition**

Try drawing your own handwritten digits and see how the trained MLP model classifies them.

🔗 **Streamlit App:** [Add your Streamlit deployment URL here]

## 📌 Project Overview

Handwritten Digit Recognition is a computer vision classification task that aims to identify numerical digits from handwritten images.

In this project, I developed an MLP neural network using PyTorch to classify grayscale images into 10 categories, representing digits from 0 to 9.

The project covers:

- Loading and preprocessing the MNIST dataset.
- Building an MLP neural network architecture.
- Training the model using PyTorch.
- Evaluating model performance on unseen MNIST test data.
- Visualizing training loss and classification results.
- Deploying an interactive prediction application using Streamlit.

## 📊 Dataset

This project uses the **MNIST Handwritten Digit Dataset**.

MNIST contains 70,000 grayscale images of handwritten digits.

| Dataset Information | Details |
|---|---|
| Total images | 70,000 |
| Training images | 60,000 |
| Testing images | 10,000 |
| Image dimensions | 28 × 28 pixels |
| Number of classes | 10 (0–9) |
| Image format | Grayscale |

Each image is converted into a tensor and flattened into 784 input features before being processed by the MLP.

## 🧠 Model Architecture

The project uses a **Multilayer Perceptron (MLP)**, a type of feedforward artificial neural network.

### Network Structure

```text
Input Image (28 × 28)
        |
        v
Flatten Layer (784)
        |
        v
Fully Connected Layer
      784 → 128
        |
        v
    ReLU Activation
        |
        v
Fully Connected Layer
      128 → 10
        |
        v
Output (10 Classes)
        |
        v
Predicted Digit (0–9)
```

### Model Configuration

| Component | Configuration |
|---|---|
| Input features | 784 |
| Hidden neurons | 128 |
| Activation function | ReLU |
| Output neurons | 10 |
| Loss function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Training epochs | 5 |

## 📈 Model Performance

The trained MLP achieved the following result on the MNIST test dataset:

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **97.66%** |
| Correct Predictions | 9,766 |
| Total Test Images | 10,000 |

### Training Loss

The training loss decreased over five epochs:

| Epoch | Training Loss |
|---|---:|
| 1 | 0.3390 |
| 2 | 0.1527 |
| 3 | 0.1064 |
| 4 | 0.0814 |
| 5 | 0.0650 |

This indicates that the model progressively learned from the training data.

### Visualizations

**Training Loss**

![Training Loss](images/training_loss.png)

**Confusion Matrix**

![Confusion Matrix](images/confusion_matrix.png)

**Prediction Results**

![Prediction Results](images/prediction_results.png)

## 🖥️ DigitIQ — Interactive Web Application

DigitIQ is a Streamlit application that allows users to draw handwritten digits directly on a digital canvas.

### Features

- Interactive drawing canvas.
- Handwritten digit recognition from 0 to 9.
- Image preprocessing to 28 × 28 pixels.
- Predicted digit display.
- Prediction confidence.
- Probability distribution across all 10 classes.
- GPU acceleration when available.

### Application Workflow

```text
User Draws a Digit
        |
        v
Canvas Image
        |
        v
Image Preprocessing
        |
        v
28 × 28 Grayscale Image
        |
        v
Trained MLP Model
        |
        v
Prediction and Probabilities
        |
        v
Display Results in Streamlit
```

## ⚠️ Model Limitations

The model is trained using the MNIST handwritten digit dataset. Therefore, it performs best on handwriting patterns that are visually similar to the examples in the training dataset.

Predictions may become less accurate when users provide:

- Unusual handwriting styles.
- Highly distorted or irregular digits.
- Digits with uncommon proportions or shapes.
- Handwriting significantly different from MNIST examples.

The model may occasionally produce incorrect predictions even with high confidence.

**Important:** The reported 97.66% accuracy is measured on the MNIST test dataset. It does not guarantee the same accuracy on arbitrary user-drawn handwriting.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Neural network development and training |
| Torchvision | MNIST dataset loading |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation and visualization support |
| Streamlit | Interactive web application |
| Pillow | Image processing |
| streamlit-drawable-canvas | Interactive drawing canvas |

## 📂 Project Structure

```text
Handwritten-Digit-Recognition/
│
├── architecture/
│   ├── system_architecture.md
│   └── mlp_architecture.md
│
├── images/
│   ├── training_loss.png
│   ├── confusion_matrix.png
│   └── prediction_results.png
│
├── models/
│   └── digit_models.pth
│
├── notebooks/
│   └── model_visualization.ipynb
│
├── train.py
├── predict.py
├── test_model.py
├── app.py
├── requirements.txt
└── README.md
```

*Note: The MNIST dataset is downloaded locally and is not included in the Git repository.*

## ⚙️ Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Chheangdaravichea/Handwritten-Digit-Recognition.git

cd Handwritten-Digit-Recognition
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Model

```bash
python train.py
```

The trained model checkpoint will be saved in:

```text
models/digit_models.pth
```

### 5. Run the Interactive Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit to use DigitIQ.

**Note:** The application requires a trained model checkpoint. If you already have `models/digit_models.pth`, you can run the application without training again.

## 👨‍💻 Author

**Chheang Daravichea**

Computer Science Student | Machine Learning Enthusiast

- GitHub: [@Chheangdaravichea](https://github.com/Chheangdaravichea)

---

⭐ If you find this project interesting, feel free to explore the repository!
