![HouseAI project banner](assets/project-banner.svg)

# HouseAI — Explainable House Price Prediction

**An XGBoost regression project with a Streamlit prediction interface and SHAP-based local explanations.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EC6B23?logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-6A5ACD)

## Project overview

HouseAI estimates a property's price from structured property attributes. The training script reads `data/train.csv`, one-hot encodes categorical columns, splits the data into training and test sets and fits an `XGBRegressor`. The Streamlit application collects a subset of property attributes, aligns them to the saved training feature columns, displays a prediction and generates a SHAP waterfall explanation.

The project demonstrates a compact end-to-end regression workflow; its output is an estimate from the supplied dataset, not a professional valuation.

## Problem and workflow

The task is to learn a mapping from property characteristics to the dataset's `price` target, then expose the trained estimator through a simple interactive interface.

<p align="center">
  <img src="assets/workflow-overview.svg" alt="HOUSEAI · EXPLAINABLE PRICE PREDICTION — workflow diagram" width="100%">
</p>

```mermaid
flowchart TD
  A[data/train.csv] --> B[Pandas read_csv]
  B --> C[pd.get_dummies drop_first]
  C --> D[80 / 20 train-test split]
  D --> E[XGBRegressor n_estimators=200]
  E --> F[model.pkl + features.pkl]
  F --> G[Streamlit form]
  G --> H[One-hot encode submitted fields]
  H --> I[Align to saved feature columns]
  I --> J[Price prediction]
  J --> K[SHAP waterfall]
  F --> L[Feature importance chart]
```

## Implemented features

- XGBoost regression with 200 estimators.
- Pandas one-hot encoding of categorical training columns.
- An 80/20 train/test split.
- Persisted model and ordered feature names in `models/`.
- Streamlit inputs for area, bedrooms, bathrooms, stories, parking, main-road access, basement, air conditioning and furnishing status.
- Input-column alignment against the saved training feature list.
- A SHAP waterfall explanation for a prediction.
- A chart of the ten highest model feature-importance values.
- Automatic training attempt by the Streamlit app when the model artifact is absent.

## Dataset and evaluation

The checked-in `data/train.csv` is the training input. The script expects a target column named `price`. Categorical columns are encoded with `pandas.get_dummies(drop_first=True)`; the split uses `test_size=0.2`.

The script prints `model.score(X_test, y_test)`, which is the estimator's R² score for that run. It does **not** calculate or persist MAE or RMSE. There is no fixed `random_state`, so the split and reported score can change between runs. No numeric metric is published here because a fresh training run was not executed during this documentation update.

## Technology

| Tool | Use |
|---|---|
| Python | Training and application logic |
| Pandas | CSV loading and one-hot encoding |
| Scikit-learn | Train/test split |
| XGBoost | Regression estimator |
| Streamlit | Interactive application |
| SHAP | Per-prediction explanation |
| Matplotlib | SHAP plot rendering |
| NumPy | Feature-importance ordering |

## Installation and execution

### Prerequisites

- Python 3.9+ (choose a version supported by the installed XGBoost / SHAP wheels)
- Git
- pip

### 1. Clone and enter the repository

```bash
git clone https://github.com/anuraag55-git/house-price-ml.git
cd house-price-ml
```

### 2. Create a virtual environment

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train the model

Run from the repository root:

```bash
python src/train.py
```

This creates `models/model.pkl` and `models/features.pkl`, then prints the held-out R² score. The generated model files are runtime artifacts and are not included in the current tracked tree.

### 5. Launch Streamlit

```bash
streamlit run app/app.py
```

Open the local URL printed by Streamlit. The app attempts to train the model if `models/model.pkl` is missing. If training fails, resolve the dependency or dataset issue before starting the app again.

## Using the application

1. Enter the property area in square feet.
2. Select bedroom, bathroom and story counts.
3. Choose parking, main-road access, basement, air-conditioning and furnishing values.
4. Select **Predict Price**.
5. Review the estimated price and SHAP waterfall plot.
6. Inspect the feature-importance chart.

## Repository structure

```text
house-price-ml/
├── app/
│   └── app.py
├── assets/
│   └── project-banner.svg
├── data/
│   └── train.csv
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
└── requirements.txt
```

Note: `src/preprocess.py` provides reusable CSV loading and one-hot encoding helpers, while the current `src/train.py` performs its own preprocessing inline. The Streamlit app also contains its own input-preparation function.

## Screenshots

No verified Streamlit runtime screenshot is currently stored in this project repository. The banner above is decorative project artwork, not an application capture. A real prediction and SHAP screenshot should be added after running the app locally.

## Validation and limitations

- The training code is source-inspected; it was not executed during this documentation pass.
- No current MAE, RMSE or R² result is asserted.
- No fixed seed is configured for the train/test split.
- The Streamlit input form exposes fewer fields than the complete training dataset may contain; unprovided one-hot columns are filled with zero.
- The app loads pickle artifacts, which should only be sourced from trusted training runs.
- The prediction is dataset-dependent and should not be interpreted as a market valuation.
- The Streamlit app catches prediction-time exceptions and displays the exception message in the interface.

## Future improvements

- Set a reproducible split seed and report R², MAE and RMSE.
- Add cross-validation and compare against a simple baseline.
- Consolidate preprocessing so training and inference share one implementation.
- Validate input ranges and categorical options against the training schema.
- Add a genuine screenshot and a sample prediction with its SHAP explanation.
- Document the dataset origin, licence and data dictionary.

## Author

**Popuri Anuraag** · [GitHub](https://github.com/anuraag55-git)
