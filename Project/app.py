import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

print("===== K-Means Clustering =====\n")

# Load Dataset
df = pd.read_csv("customer_data.csv")

# Features
X = df[["Age", "AnnualIncome"]]

# KMeans Model
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train Model
df["Cluster"] = model.fit_predict(X)

print(df)

# Cluster Centers
print("\nCluster Centers:")
print(model.cluster_centers_)

# Visualization
plt.figure(figsize=(8,5))

plt.scatter(
    df["Age"],
    df["AnnualIncome"],
    c=df["Cluster"]
)

plt.scatter(
    model.cluster_centers_[:,0],
    model.cluster_centers_[:,1],
    marker="X",
    s=200
)

plt.title("Customer Segmentation")
plt.xlabel("Age")
plt.ylabel("Annual Income")

plt.savefig("clusters.png")
plt.show()