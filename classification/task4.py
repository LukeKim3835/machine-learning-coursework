import os
import pickle
import numpy as np

from sklearn.decomposition import PCA


def load_batch(batch_path):

    with open(batch_path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")


    X = batch[b"data"]               # shape (N, 3072)
    y = np.array(batch[b"labels"])   # shape (N,)
    return X, y


def load_cifar10(data_dir):

    X_all = []
    y_all = []

    # 5 training batches
    for i in range(1, 6):
        batch_path = os.path.join(data_dir, f"data_batch_{i}")
        X, y = load_batch(batch_path)
        X_all.append(X)
        y_all.append(y)

    X_train = np.concatenate(X_all, axis=0)
    y_train = np.concatenate(y_all, axis=0)

    # test batch
    test_batch_path = os.path.join(data_dir, "test_batch")
    X_test, y_test = load_batch(test_batch_path)

    # Normalise pixel values to [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    return X_train, y_train, X_test, y_test


def main():

    data_dir = "cifar-10-batches-py"

    print("Loading CIFAR-10 from:", data_dir)
    X_train, y_train, X_test, y_test = load_cifar10(data_dir)

    print(f"Original X_train shape: {X_train.shape}")  # (50000, 3072)
    print(f"Original X_test  shape: {X_test.shape}")   # (10000, 3072)


    n_components = 200
    print(f"\nPerforming PCA to reduce dimension to {n_components}...")


    pca = PCA(n_components=n_components, random_state=42)


    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    print(f"Reduced X_train shape: {X_train_pca.shape}")  # (50000, 200)
    print(f"Reduced X_test  shape: {X_test_pca.shape}")   # (10000, 200)


    explained_variance_ratio = pca.explained_variance_ratio_.sum()
    print(f"Total explained variance ratio with {n_components} components: "
          f"{explained_variance_ratio:.4f}")


    output_path = "cifar10_pca200.npz"
    np.savez_compressed(
        output_path,
        X_train=X_train_pca,
        y_train=y_train,
        X_test=X_test_pca,
        y_test=y_test,
    )
    print(f"\nSaved PCA-reduced data to '{output_path}'.")


if __name__ == "__main__":
    main()

