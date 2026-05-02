import pickle
import pandas as pd
import shap
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = pickle.load(open(os.path.join(BASE_DIR, "models/model.pkl"), "rb"))
features = pickle.load(open(os.path.join(BASE_DIR, "models/features.pkl"), "rb"))

explainer = shap.Explainer(model)

def prepare_input(user_input_dict):
    df = pd.DataFrame([user_input_dict])

    df = pd.get_dummies(df)

    for col in features:
        if col not in df:
            df[col] = 0

    df = df[features]

    return df

def predict_price(input_df):
    return model.predict(input_df)[0]

def get_shap_values(input_df):
    return explainer(input_df)