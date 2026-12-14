
# CodeAlpha - Advanced Car Price Prediction
# Model Training Pipeline

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------- LOAD DATA ----------------

df = pd.read_csv("car data.csv/car data.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())

# ---------------- DATA CLEANING ----------------

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# ---------------- FEATURES ----------------

categorical_features = [
    "Car_Name",
    "Fuel_Type",
    "Selling_type",
    "Transmission"
]

numerical_features = [
    "Year",
    "Present_Price",
    "Driven_kms",
    "Owner"
]

X = df[categorical_features + numerical_features]
y = df["Selling_Price"]

# ---------------- PREPROCESSING ----------------

preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_features
    ),
    (
        "numerical",
        "passthrough",
        numerical_features
    )
])

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- MODELS ----------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42
    )
}

best_model = None
best_score = -float("inf")
best_name = ""

for name, estimator in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("\nModel:", name)
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    if r2 > best_score:
        best_score = r2
        best_model = pipeline
        best_name = name

# ---------------- SAVE MODEL ----------------

joblib.dump(best_model, "car_price_model.pkl")

print("\nBest Model:", best_name)
print("Best R2:", round(best_score, 4))
print("Model saved as car_price_model.pkl")

# Save model metadata
joblib.dump(
    {
        "model_name": best_name,
        "r2_score": best_score,
        "dataset_rows": len(df)
    },
    "model_info.pkl"
)

print("Training completed successfully!")
