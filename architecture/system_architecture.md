
# Handwritten Digit Recognition — System Architecture

This diagram illustrates the complete workflow of our project, from loading the MNIST dataset to deploying the trained MLP model in a Streamlit application.

```mermaid
flowchart TD
    A["MNIST Dataset"] --> B["Data Preprocessing"]

    B --> C["Training Dataset<br/>60,000 images"]
    B --> D["Test Dataset<br/>10,000 images"]

    C --> E["DataLoader<br/>Batch Size: 64"]
    E --> F["MLP Neural Network<br/>784 → 128 → 10"]

    F --> G["Calculate Loss<br/>CrossEntropyLoss"]
    G --> H["Backpropagation"]
    H --> I["Adam Optimizer<br/>Update Weights"]
    I --> F

    I --> J["Trained Model"]
    J --> K[("digit_models.pth<br/>Saved Weights")]

    D --> L["Evaluation DataLoader"]
    K --> M["Load Trained Model"]
    L --> N["Model Evaluation"]
    M --> N
    N --> O["Performance Metrics<br/>Accuracy · Confusion Matrix"]

    K --> P["Streamlit Application"]
    Q["User Uploads Image"] --> R["Image Preprocessing"]
    R --> P
    P --> S["MLP Prediction"]
    S --> T["Predicted Digit<br/>0–9 + Confidence"]
```
