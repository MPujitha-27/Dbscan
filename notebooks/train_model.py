
"""
=========================================================
Handwritten Digit Clustering using DBSCAN
=========================================================

1. Load Digits Dataset
2. Data Preprocessing
3. Standard Scaling
4. PCA
5. DBSCAN Clustering
6. RandomForest Prediction Model
7. Save Models
=========================================================
"""

import os
import pickle
import warnings

import pandas as pd
import numpy as np

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# =====================================================
# PATHS
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading Digits Dataset...")

digits = load_digits()

X = digits.data
y = digits.target

feature_names = [
    f"pixel_{i}"
    for i in range(X.shape[1])
]

df = pd.DataFrame(
    X,
    columns=feature_names
)

df["Digit"] = y

print("Dataset Shape:", df.shape)

# =====================================================
# FEATURES
# =====================================================

X_features = df.drop(
    "Digit",
    axis=1
)

# =====================================================
# SCALING
# =====================================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X_features
)

print("Scaling Completed")

# =====================================================
# PCA
# =====================================================

print("\nApplying PCA...")

pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(
    X_scaled
)

print(
    "Explained Variance:",
    round(
        pca.explained_variance_ratio_.sum()*100,
        2
    ),
    "%"
)

# =====================================================
# DBSCAN
# =====================================================

print("\nTraining DBSCAN...")

dbscan = DBSCAN(
    eps=1.8,
    min_samples=5
)

clusters = dbscan.fit_predict(
    X_scaled
)

df["Cluster"] = clusters

print("DBSCAN Completed")

# =====================================================
# PCA COLUMNS
# =====================================================

df["PCA1"] = X_pca[:, 0]
df["PCA2"] = X_pca[:, 1]

# =====================================================
# CLUSTER INFORMATION
# =====================================================

n_clusters = len(
    set(clusters)
) - (
    1 if -1 in clusters else 0
)

noise_points = (
    clusters == -1
).sum()

print(
    "\nTotal Clusters:",
    n_clusters
)

print(
    "Noise Points:",
    noise_points
)

# =====================================================
# CLUSTER PROFILE
# =====================================================

cluster_profile = (
    df.groupby("Cluster")
    .mean(numeric_only=True)
    .round(2)
)

cluster_profile.reset_index(
    inplace=True
)

cluster_profile.to_csv(
    os.path.join(
        MODEL_DIR,
        "cluster_profiles.csv"
    ),
    index=False
)

# =====================================================
# RANDOM FOREST
# =====================================================

print("\nTraining RandomForest...")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(
    X_scaled,
    clusters
)

print("RandomForest Trained")

# =====================================================
# SAVE FEATURE NAMES
# =====================================================

with open(
    os.path.join(
        MODEL_DIR,
        "feature_names.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        feature_names,
        f
    )

# =====================================================
# SAVE MODELS
# =====================================================

print("\nSaving Models...")

with open(
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        scaler,
        f
    )

with open(
    os.path.join(
        MODEL_DIR,
        "pca.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        pca,
        f
    )

with open(
    os.path.join(
        MODEL_DIR,
        "dbscan.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        dbscan,
        f
    )

with open(
    os.path.join(
        MODEL_DIR,
        "rf_classifier.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        rf,
        f
    )

# =====================================================
# SAVE DATASET
# =====================================================

df.to_csv(
    os.path.join(
        MODEL_DIR,
        "clustered_digits.csv"
    ),
    index=False
)

print("Files Saved Successfully")

# =====================================================
# CLUSTER SUMMARY
# =====================================================

print("\nCluster Distribution")

print(
    df["Cluster"]
    .value_counts()
)

print("\nTraining Completed Successfully")
print("=" * 60)

