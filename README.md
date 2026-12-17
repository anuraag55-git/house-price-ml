# House Price Prediction

A machine-learning project for training a house-price prediction model and exploring the prediction workflow through a Streamlit application.

## Project workflow

- Install the Python dependencies.
- Run the training script from the `src` directory.
- Launch the Streamlit application from the repository root.

## Tech stack

- Python
- Machine Learning
- Streamlit

## Getting started

Clone the repository:

```bash
git clone https://github.com/anuraag55-git/house-price-ml.git
cd house-price-ml
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
cd src
python train.py
cd ..
```

Launch the application:

```bash
streamlit run app/app.py
```

## Project structure

```text
.
├── src/
│   └── train.py
├── app/
│   └── app.py
└── requirements.txt
```

## Project focus

The project demonstrates a basic end-to-end machine-learning workflow: preparing a training environment, executing a model-training script, and exposing the application through an interactive Streamlit interface.

## Further documentation

Add the dataset source, feature descriptions, model type, evaluation metrics and representative predictions here once verified against the implementation. These details are intentionally not assumed.

---

*Built as a practical machine-learning project.*
