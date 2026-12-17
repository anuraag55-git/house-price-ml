<div align="center">

# House Price Prediction

**A machine learning project with a Streamlit application**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-2563EB?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</div>

## Overview

House Price Prediction is a Python machine learning project that includes a model-training workflow and a Streamlit application.

The repository separates model training from the user-facing application: the training script is located in `src/`, while the Streamlit interface is located in `app/`.

## Workflow

```mermaid
flowchart TD
    A[Project data] --> B[Training script]
    B --> C[Model training]
    C --> D[Saved model or artifacts]
    D --> E[Streamlit application]
    E --> F[Prediction interface]
```

*The diagram describes the high-level workflow; consult the source files for the exact dataset, preprocessing steps, estimator and saved-artifact names.*

## Features

- Python-based machine learning workflow
- Dedicated training script
- Streamlit application interface
- Separate training and application directories

## Technology Stack

| Technology | Role |
|---|---|
| Python | Core implementation |
| Machine Learning | House-price prediction workflow |
| Streamlit | Interactive application |

## Getting Started

### Prerequisites

- Python
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/anuraag55-git/house-price-ml.git
cd house-price-ml
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
cd src
python train.py
```

### 4. Launch the Streamlit application

Return to the repository root and run:

```bash
cd ..
streamlit run app/app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

## Repository Layout

```text
house-price-ml/
├── src/
│   └── train.py
├── app/
│   └── app.py
└── requirements.txt
```

This is a high-level view based on the documented entry points. Additional files and folders may be present.

## Reproducibility Notes

- Run the training script before launching the application if the model artifacts are not already available.
- Keep the dataset and model artifacts in the locations expected by the source code.
- Check the dependency file before creating a fresh environment.
- The dataset, feature definitions, model evaluation metrics and exact estimator should be documented from the implementation before making performance claims.

## Future Improvements

- Document the dataset source, licence and feature definitions
- Explain preprocessing and model selection
- Add evaluation metrics and a baseline comparison
- Include a sample prediction walkthrough
- Add genuine screenshots of the Streamlit interface

---

<div align="center">

**House Price Prediction — From data preparation to an interactive prediction workflow.**

</div>
