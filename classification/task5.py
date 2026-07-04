import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_batch(batch_path):

    with open(batch_path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    X = batch[b"data"]
    y = np.array(batch[b"labels"])
    return X, y


def load_original_test_images(data_dir):

    test_batch_path = os.path.join(data_dir, "test_batch")
    X_test_raw, _ = load_batch(test_batch_path)

    # Reshape: (N, 3, 32, 32) -> Transpose to (N, 32, 32, 3) for plotting
    X_test_img = X_test_raw.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return X_test_img


def main():

    data_path = "cifar10_pca200.npz"
    if not os.path.exists(data_path):
        print(f"Error: '{data_path}' not found. Please run task4.py first.")
        return

    data = np.load(data_path)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    print("Loaded PCA-reduced CIFAR-10 data from:", data_path)
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test  shape: {X_test.shape}")


    base_tree = DecisionTreeClassifier(random_state=42)

    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 20, 100],
        "min_samples_leaf": [1, 5, 10],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=base_tree,
        param_grid=param_grid,
        scoring="accuracy",
        n_jobs=-1,
        cv=cv,
        verbose=1
    )

    print("\nStarting cross-validation for Decision Tree...")
    grid_search.fit(X_train, y_train)

    print("\n=== Decision Tree Cross-validation Results ===")
    print(f"Best CV accuracy: {grid_search.best_score_:.4f}")
    print("Best hyperparameters:")
    print(grid_search.best_params_)


    best_tree = grid_search.best_estimator_
    y_test_pred = best_tree.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)

    print("\n=== Decision Tree Final Performance ===")
    print(f"Test accuracy: {test_acc:.4f}")


    misclassified_indices = np.where(y_test != y_test_pred)[0]
    print(f"\nNumber of misclassified images: {len(misclassified_indices)}")

    if len(misclassified_indices) > 0:

        data_dir = "cifar-10-batches-py"
        try:
            X_test_img = load_original_test_images(data_dir)


            np.random.seed(42)
            sample_indices = np.random.choice(misclassified_indices, 5, replace=False)

            plt.figure(figsize=(15, 3))
            for i, idx in enumerate(sample_indices):
                plt.subplot(1, 5, i + 1)
                plt.imshow(X_test_img[idx])

                true_label = CIFAR10_CLASSES[y_test[idx]]
                pred_label = CIFAR10_CLASSES[y_test_pred[idx]]

                plt.title(f"True: {true_label}\nPred: {pred_label}", fontsize=10, color='red')
                plt.axis("off")

            plt.tight_layout()
            plt.show()
            print("Displayed 5 misclassified images.")

        except FileNotFoundError:
            print(f"Warning: Could not find '{data_dir}' to load original images")
    else:
        print("No misclassified images found (100% accuracy).")


if __name__ == "__main__":
    main()