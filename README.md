# Machine Learning Coursework — Regression, Classification, Clustering & Sequential Models

A collection of four self-contained machine-learning studies completed for
**COMS30083 (Applied Machine Learning)**. Each part tackles a different problem
family — from tabular regression to image classification, unsupervised
clustering, and probabilistic sequence modelling — and compares several
modelling approaches on the same task to reason about the
**bias–variance / accuracy–interpretability trade-offs**.

> Author: **Luke Kim** · Written with `scikit-learn`, `PyTorch`, `PyMC`, and `hmmlearn`.

---

## Contents

| Part | Problem | Dataset | Models compared | Key metric |
|------|---------|---------|-----------------|------------|
| [Regression](regression/) | Predict individual medical insurance charges | `regression_insurance.csv` (1,338 rows) | Linear Regression · PyTorch MLP · Bayesian Linear Regression (PyMC) | Test RMSE |
| [Classification](classification/) | Classify CIFAR-10 images (10 classes) | CIFAR-10 → PCA(200) | Decision Tree · Random Forest · SVM (RBF) | Test accuracy |
| [Clustering](clustering/) | Cluster handwritten digits | MNIST-784 → PCA(50) | K-Means vs. Gaussian Mixture Model | ARI / NMI / Silhouette |
| [Sequential](sequential/) | Model deaths vs. temperature sequences | England & Wales deaths/temps | Supervised vs. Unsupervised HMM | Distribution / transition fit |

Each folder also contains a short **PDF report** discussing the results in depth.

---

## Results at a glance

### Regression — medical insurance charges
Response variable is `charges`; features include age, BMI, smoker status, region, etc.

| Model | Train RMSE | Test RMSE |
|-------|-----------:|----------:|
| Linear Regression | 6,105.5 | 5,796.3 |
| **Neural Network (2-layer MLP)** | 3,357.5 | **5,084.8** |
| Bayesian Linear Regression (PyMC) | — | posterior noise σ ≈ 6,138 |

The MLP generalises best (~712 lower test RMSE than the linear model), suggesting
nonlinear interactions in the data. The linear and Bayesian models remain far more
**interpretable** — both agree that *smoker status* is by far the strongest driver of
charges (≈ +$11.8k–12.7k). A classic accuracy-vs-interpretability trade-off.

### Classification — CIFAR-10 (PCA to 200 components, ~94.6% variance retained)

| Classifier | Test accuracy |
|------------|--------------:|
| Decision Tree | 31.40% |
| Random Forest | 47.51% |
| **SVM (RBF, C=10, γ=0.01)** | **56.39%** |

A single tree underfits the high-dimensional pixel structure; bagging (Random
Forest) cuts variance and adds ~16 points; the margin-based SVM handles the
high-dimensional space best. All tuned with `GridSearchCV` + `StratifiedKFold`.
SVM CV was run on a 20k stratified subset for tractability, then refit on the full set.

### Clustering — MNIST (K-Means vs. GMM on PCA features)

- **PCA dimension is a trade-off:** 30 dims underfits (discards discriminative
  detail), 80–100 dims destabilises GMM covariance estimation. **PCA = 50** gave
  the best, most stable ARI/NMI.
- **GMM beats K-Means** on ARI/NMI: handwritten digits form anisotropic, overlapping
  clouds that full-covariance Gaussians fit better than isotropic K-Means clusters
  (K-Means only wins on silhouette — compact spherical clusters).
- Final model **GMM, k = 12** surfaces interpretable *style-based sub-clusters*
  (e.g. upright vs. slanted "1"s), while overlapping digits (3/5/8) form lower-purity clusters.

### Sequential — Hidden Markov Models
Two HMMs over discretised death levels: **HMM1** estimated *supervised* from
temperature states (with Laplace smoothing), **HMM2** trained *unsupervised* via
Baum–Welch (`hmmlearn`). HMM1 reproduces the observed death-level distribution and
temperature-driven transition dynamics more faithfully; HMM2, lacking the external
temperature signal, overestimates state stability.

---

## Repository structure

```
.
├── regression/           # Task 1–3: linear, neural net, Bayesian regression
│   ├── task1.py          #   Linear Regression (sklearn Pipeline)
│   ├── task2.py          #   PyTorch MLP with target scaling
│   ├── task3.py          #   Bayesian Linear Regression (PyMC / MCMC)
│   └── report_regression.pdf
├── classification/       # Task 4–7: CIFAR-10 image classification
│   ├── task4.py          #   Load CIFAR-10 + PCA(200) → cifar10_pca200.npz
│   ├── task5.py          #   Decision Tree + GridSearchCV
│   ├── task6.py          #   Random Forest + GridSearchCV
│   ├── task7.py          #   SVM (subset CV, full refit)
│   └── report_classification.pdf
├── clustering/           # K-Means vs. GMM on MNIST
│   ├── clustering.ipynb
│   └── report_clustering.pdf
├── sequential/           # Supervised & unsupervised HMMs
│   ├── hmms.py
│   └── report_seq.pdf
├── data/
│   └── regression_insurance.csv
├── docs/
│   └── assignment_brief.pdf
├── requirements.txt
└── README.md
```

---

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Regression (self-contained — data is included)
```bash
python regression/task1.py     # Linear Regression
python regression/task2.py     # PyTorch MLP
python regression/task3.py     # Bayesian Linear Regression (MCMC — takes a few minutes)
```

### Classification (requires the CIFAR-10 dataset — not committed)
Download the Python version of CIFAR-10 from
<https://www.cs.toronto.edu/~kriz/cifar.html>, extract it so that
`cifar-10-batches-py/` sits next to the scripts, then run **task4 first** to
produce the PCA cache:

```bash
cd classification
python task4.py                # writes cifar10_pca200.npz
python task5.py                # Decision Tree
python task6.py                # Random Forest
python task7.py                # SVM
```

### Clustering
```bash
jupyter notebook clustering/clustering.ipynb   # MNIST is fetched via sklearn's fetch_openml
```

### Sequential
```bash
python sequential/hmms.py      # dataset is fetched via pymc.get_data
```

> **Note:** datasets (CIFAR-10, MNIST) and generated artifacts (`*.npz`, `*.png`)
> are intentionally excluded from version control via `.gitignore`.
