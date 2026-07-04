from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


def main():

    file_name = Path(__file__).resolve().parent.parent / "data" / "regression_insurance.csv"
    data = pd.read_csv(file_name)


    X = data.drop(columns=["charges"])
    y = data["charges"]

    # 2. Train / Test (80 / 20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42
    )


    numeric_features = ["age", "bmi", "children"]
    categorical_features = ["sex", "smoker", "region"]


    numeric_transformer = StandardScaler()

    # OneHotEncoder
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )


    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )


    model = LinearRegression()

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


    pipeline.fit(X_train, y_train)


    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    print("=== Linear Regression Results ===")
    print(f"Train RMSE: {train_rmse:.3f}")
    print(f"Test  RMSE: {test_rmse:.3f}")
    print()


    preprocess = pipeline.named_steps["preprocess"]
    lin_model = pipeline.named_steps["model"]

    feature_names = preprocess.get_feature_names_out()
    coefficients = lin_model.coef_

    print("=== Coefficients (feature : value) ===")
    for name, coef in zip(feature_names, coefficients):

        print(f"{name}: {coef:.3f}")


    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_test_pred, alpha=0.6)
    plt.xlabel("Actual charges")
    plt.ylabel("Predicted charges")
    plt.title("Linear Regression: Predicted vs Actual Charges (Test set)")


    min_val = min(y_test.min(), y_test_pred.min())
    max_val = max(y_test.max(), y_test_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()