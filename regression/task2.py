from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def build_preprocessor(numeric_features, categorical_features):

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


class RegressionMLP(nn.Module):


    def __init__(self, input_dim, hidden_dim1=64, hidden_dim2=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, 1),
        )

    def forward(self, x):
        return self.net(x)


def evaluate_rmse(model, data_loader, y_scaler, device):

    model.eval()
    preds_list = []
    actuals_list = []

    with torch.no_grad():
        for xb, yb in data_loader:
            xb = xb.to(device)

            pred = model(xb)


            preds_list.append(pred.cpu().numpy())
            actuals_list.append(yb.numpy())


    preds_arr = np.vstack(preds_list)
    actuals_arr = np.vstack(actuals_list)


    preds_original = y_scaler.inverse_transform(preds_arr)
    actuals_original = y_scaler.inverse_transform(actuals_arr)


    mse = np.mean((preds_original - actuals_original) ** 2)
    rmse = np.sqrt(mse)

    return rmse, preds_original, actuals_original


def main():

    file_name = Path(__file__).resolve().parent.parent / "data" / "regression_insurance.csv"
    data = pd.read_csv(file_name)

    X = data.drop(columns=["charges"])
    y = data["charges"].values


    y = y.reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )


    numeric_features = ["age", "bmi", "children"]
    categorical_features = ["sex", "smoker", "region"]


    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)


    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_test_scaled = y_scaler.transform(y_test)


    X_train_tensor = torch.tensor(X_train_proc, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_proc, dtype=torch.float32)


    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32)

    batch_size = 64
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


    input_dim = X_train_proc.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RegressionMLP(input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    torch.manual_seed(42)


    num_epochs = 300

    print("Start Training with Scaled Target...")
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            n_samples += xb.size(0)

        epoch_loss = running_loss / n_samples

        if epoch % 50 == 0 or epoch == 1:

            print(f"Epoch {epoch:3d}/{num_epochs} - Train MSE (Scaled): {epoch_loss:.4f}")


    train_rmse, _, _ = evaluate_rmse(model, train_loader, y_scaler, device)
    test_rmse, test_preds, test_actuals = evaluate_rmse(model, test_loader, y_scaler, device)

    print("\n=== Neural Network Regression Results (Optimized) ===")
    print(f"Train RMSE: {train_rmse:.3f}")
    print(f"Test  RMSE: {test_rmse:.3f}")


    plt.figure(figsize=(8, 6))
    plt.scatter(test_actuals, test_preds, alpha=0.6)
    plt.xlabel("Actual charges")
    plt.ylabel("Predicted charges")
    plt.title("Optimized NN: Predicted vs Actual Charges")


    min_val = min(test_actuals.min(), test_preds.min())
    max_val = max(test_actuals.max(), test_preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()