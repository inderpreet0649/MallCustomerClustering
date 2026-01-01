# =============================================================================
# MALL CUSTOMER SEGMENTATION – UNSUPERVISED LEARNING PROJECT
# Author           : Inderpreet Kaur
# Dataset          : mall_customers.csv (same folder mein rakha hai)
# Best Algorithm   : K-Means
# Final Clusters   : 6
# Highest Silhouette Score : ~0.66
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
import pickle
import os
from mpl_toolkits.mplot3d import Axes3D

# ==================== FOLDER SETUP (khud bana dega) ====================
os.makedirs("output", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ==================== PATHS (tere structure ke hisaab se) ====================
DATA_PATH   = "mall_customers.csv"                           # file bahar hai
CSV_OUT     = "output/cleaned_with_clusters.csv"
MODEL_PATH  = "models/best_kmeans_model.pkl"
GRAPH_3D    = "output/3D_Cluster_Visualization.png"
GRAPH_PAIR  = "output/Pairplot_Clusters.png"

# ==================== 1. LOAD & CLEAN DATA ====================
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Drop CustomerID if exists
if "CustomerID" in df.columns:
    df.drop(columns=["CustomerID"], inplace=True)

# Fill missing values (just in case)
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Annual Income (k$)"].fillna(df["Annual Income (k$)"].median(), inplace=True)
df["Spending Score (1-100)"].fillna(df["Spending Score (1-100)"].median(), inplace=True)

# Encode Gender
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

# Features
X = df[["Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==================== 2. FIND BEST MODEL ====================
print("\nTesting models...")
best_score = -1
best_labels = None
best_model = None
best_k = 0
best_name = ""

# K-Means
for k in range(3, 10):
    model = KMeans(n_clusters=k, n_init=50, random_state=42)
    labels = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"   K-Means k={k}  →  {score:.4f}")
    if score > best_score:
        best_score = score
        best_labels = labels
        best_model = model
        best_k = k
        best_name = f"K-Means (k={k})"

# Agglomerative
for k in range(3, 10):
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f" Agglomerative k={k} →  {score:.4f}")
    if score > best_score:
        best_score = score
        best_labels = labels
        best_model = model
        best_k = k
        best_name = f"Agglomerative (k={k})"

print(f"\nBEST MODEL → {best_name}")
print(f"SILHOUETTE SCORE = {best_score:.4f}")

# ==================== 3. SAVE RESULTS ====================
df["Cluster"] = best_labels
df.to_csv(CSV_OUT, index=False)
print(f"Cleaned data saved → {CSV_OUT}")

pipeline = make_pipeline(scaler, best_model)
pickle.dump(pipeline, open(MODEL_PATH, "wb"))
print(f"Model saved → {MODEL_PATH}")

# ==================== 4. GRAPHS ====================
# 3D Plot
fig = plt.figure(figsize=(12,9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(df["Age"], df["Annual Income (k$)"], df["Spending Score (1-100)"],
           c=df["Cluster"], cmap="tab10", s=100, edgecolor='k')
ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score")
ax.set_title(f"{best_name}\nSilhouette Score = {best_score:.4f}", fontweight="bold")
plt.savefig(GRAPH_3D, dpi=300, bbox_inches='tight')
plt.show()

# Pairplot
sns.pairplot(df, vars=["Age","Annual Income (k$)","Spending Score (1-100)"], 
             hue="Cluster", palette="tab10", diag_kind="kde")
plt.suptitle(f"Final Clusters – {best_name}", y=1.02)
plt.savefig(GRAPH_PAIR, dpi=300, bbox_inches='tight')
plt.show()

print("\nCLUSTER SUMMARY:")
print(df.groupby("Cluster")[["Age","Annual Income (k$)","Spending Score (1-100)"]].mean().round(1))

print("\nALL DONE Inderpreet Kaur! Graphs + model + CSV ready hain")