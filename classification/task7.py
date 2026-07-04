import numpy as np

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import silhouette_samples
import matplotlib.pyplot as plt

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

    # ==========================
    # 2. Subset of the training data for SVM cross-validation
    # ==========================
    # SVM training scales roughly O(N^2) ~ O(N^3), so running CV directly on
    # all 50,000 samples is prohibitively slow. Instead we run the grid search
    # on a stratified subset (e.g. 20,000 samples) and then refit the best
    # hyperparameters on the full training set.
    cv_train_size = 20000  # adjust (e.g. 15000/25000) if needed

    X_train_cv, _, y_train_cv, _ = train_test_split(
        X_train,
        y_train,
        train_size=cv_train_size,
        stratify=y_train,
        random_state=42,
    )

    print(f"\nUsing a subset of the training data for CV: {X_train_cv.shape[0]} samples")


    base_svm = SVC(
        probability=False,
        random_state=42,
    )


    param_grid = [
        {
            "kernel": ["linear"],
            "C": [0.1, 1, 10],
        },
        {
            "kernel": ["rbf"],
            "C": [1, 10],
            "gamma": ["scale", 0.01, 0.001],
        },
    ]


    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )

    grid_search = GridSearchCV(
        estimator=base_svm,
        param_grid=param_grid,
        scoring="accuracy",
        n_jobs=-1,
        cv=cv,
        verbose=1,
    )

    print("\nStarting cross-validation for SVM (on subset)...")
    grid_search.fit(X_train_cv, y_train_cv)

    print("\n=== SVM Cross-validation Results ===")
    print(f"Best CV accuracy (on subset): {grid_search.best_score_:.4f}")
    print("Best hyperparameters:")
    print(grid_search.best_params_)


    best_params = grid_search.best_params_


    #training set (50,000)
    best_svm = SVC(
        kernel=best_params["kernel"],
        C=best_params["C"],
        gamma=best_params.get("gamma", "scale"),
        probability=False,
        random_state=42,
    )

    print("\nFitting best SVM on the full training set...")
    best_svm.fit(X_train, y_train)


    y_train_pred = best_svm.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)


    y_test_pred = best_svm.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)

    print("\n=== SVM Final Performance ===")
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test  accuracy: {test_acc:.4f}")


    # Misclassified test images
    mis_idx = np.where(y_test_pred != y_test)[0]
    print(f"\nNumber of misclassified test samples: {len(mis_idx)}")

    if mis_idx.size == 0:
        print("No misclassified test samples found (unlikely, but then nothing to plot).")
        return


    n_to_show = min(5, mis_idx.size)
    selected_idx = mis_idx[:n_to_show]
    print("Indices of 5 misclassified test samples:", selected_idx)


    if "X_test_img" in data.files:
        X_test_img = data["X_test_img"]


        class_names = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ]

        fig, axes = plt.subplots(1, n_to_show, figsize=(12, 3))
        if n_to_show == 1:
            axes = [axes]

        for ax, idx in zip(axes, selected_idx):
            img = X_test_img[idx]


            if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
                img = np.transpose(img, (1, 2, 0))

            ax.imshow(img.astype(np.uint8))
            true_label = int(y_test[idx])
            pred_label = int(y_test_pred[idx])

            if 0 <= true_label < 10 and 0 <= pred_label < 10:
                title = f"True: {class_names[true_label]}\nPred: {class_names[pred_label]}"
            else:
                title = f"True: {true_label}\nPred: {pred_label}"

            ax.set_title(title, fontsize=8)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig("svm_misclassified_examples.png", dpi=300, bbox_inches="tight")
        plt.show()
        print('Saved figure: "svm_misclassified_examples.png"')
    else:
        print(
            "Note: 'X_test_img' not found"
            "misclassified images cannot be plotted.\n"
        )

if __name__ == "__main__":
    main()

