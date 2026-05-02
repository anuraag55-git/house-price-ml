import os
import pickle
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "train.csv")
model_dir = os.path.join(BASE_DIR, "models")

os.makedirs(model_dir, exist_ok=True)

df = pd.read_csv(data_path)

df = pd.get_dummies(df, drop_first=True)

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = XGBRegressor(n_estimators=200)
model.fit(X_train, y_train)

print("Model Score:", model.score(X_test, y_test))

pickle.dump(model, open(os.path.join(model_dir, "model.pkl"), "wb"))
pickle.dump(X.columns.tolist(), open(os.path.join(model_dir, "features.pkl"), "wb"))