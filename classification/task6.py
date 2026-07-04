import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score


def main():

    data_path = "cifar10_pca200.npz"
    data = np.load(data_path)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    print("Loaded PCA-reduced CIFAR-10 data from:", data_path)
    print(f"X_train shape: {X_train.shape}")  # (50000, 200)
    print(f"X_test  shape: {X_test.shape}")   # (10000, 200)


    # Ensemble classifier: Random Forest
    base_rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
    )


    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 20],
        "max_features": ["sqrt", "log2"],
        "min_samples_split": [2, 10],
    }


    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )


    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        scoring="accuracy",
        n_jobs=-1,
        cv=cv,
        verbose=1,
    )

    print("\nStarting cross-validation for Random Forest...")
    grid_search.fit(X_train, y_train)

    print("\n=== Random Forest Cross-validation Results ===")
    print(f"Best CV accuracy: {grid_search.best_score_:.4f}")
    print("Best hyperparameters:")
    print(grid_search.best_params_)


    best_rf = grid_search.best_estimator_


    y_train_pred = best_rf.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)


    y_test_pred = best_rf.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)

    print("\n=== Random Forest Final Performance ===")
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test  accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()