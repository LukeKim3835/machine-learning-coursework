from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

import pymc as pm
import arviz as az


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def main():

    file_name = Path(__file__).resolve().parent.parent / "data" / "regression_insurance.csv"
    data = pd.read_csv(file_name)

    X = data.drop(columns=["charges"])
    y = data["charges"].values.astype(np.float64)


    y = y.reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )



    numeric_features = ["age", "bmi", "children"]
    categorical_features = ["sex", "smoker", "region"]

    preprocessor = build_preprocessor(numeric_features, categorical_features)


    X_train_proc = preprocessor.fit_transform(X_train)
    feature_names = preprocessor.get_feature_names_out()

    # y_scaling
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train).flatten()  # to 1-D array


    X_train_bayes = X_train_proc.astype(np.float64)


    n_samples, n_features = X_train_bayes.shape


    print("\nStarting MCMC Sampling with Scaled Target...")
    with pm.Model() as model:
        #Priors
        beta = pm.Normal("beta", mu=0.0, sigma=10.0, shape=n_features)


        intercept = pm.Normal("intercept", mu=0.0, sigma=10.0)


        sigma = pm.HalfNormal("sigma", sigma=10.0)


        mu = intercept + pm.math.dot(X_train_bayes, beta)

        #Likelihood
        y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_train_scaled)


        idata = pm.sample(
            draws=2000,
            tune=1000,
            target_accept=0.9,
            chains=4,
            cores=2,
            random_seed=42,
            progressbar=True,
        )


    beta_mean_scaled = idata.posterior["beta"].mean(dim=("chain", "draw")).values
    intercept_mean_scaled = idata.posterior["intercept"].mean(dim=("chain", "draw")).item()
    sigma_mean_scaled = idata.posterior["sigma"].mean(dim=("chain", "draw")).item()


    y_std = y_scaler.scale_[0]

    beta_mean_original = beta_mean_scaled * y_std
    sigma_mean_original = sigma_mean_scaled * y_std


    print("\n=== Bayesian Linear Regression Results (PyMC) ===")
    print("(Values converted back to original currency scale)\n")

    print(f"Noise (Sigma): {sigma_mean_original:.3f}")
    print("-" * 40)
    print(f"{'Feature':<25} | {'Coefficient (Effect on Charges)':>15}")
    print("-" * 40)


    coef_dict = dict(zip(feature_names, beta_mean_original))
    sorted_coefs = sorted(coef_dict.items(), key=lambda x: abs(x[1]), reverse=True)

    for name, val in sorted_coefs:
        print(f"{name:<25} | {val:>15.3f}")


if __name__ == "__main__":
    main()