import pickle
import os
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from preprocess import load_data, preprocess_data

# Ensure models folder exists
os.makedirs("../models", exist_ok=True)

# Load data
df = load_data("../data/train.csv")
df = preprocess_data(df)

# Target
X = df.drop("price", axis=1)
y = df["price"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = XGBRegressor(n_estimators=200, learning_rate=0.05)
model.fit(X_train, y_train)

print("Model Score:", model.score(X_test, y_test))

# Save model + features
pickle.dump(model, open("../models/model.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("../models/features.pkl", "wb"))