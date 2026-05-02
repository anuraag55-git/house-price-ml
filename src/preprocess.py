import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    df = df.copy()

    # Convert categorical to numbers
    df = pd.get_dummies(df, drop_first=True)

    return df