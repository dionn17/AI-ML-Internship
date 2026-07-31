import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("Week3/Day4/Iris.csv")

data = data.drop("Id", axis=1)

X = data.drop("Species", axis=1)
y = data["Species"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_data = pd.DataFrame(X_pca, columns=["Principal Component 1", "Principal Component 2"])

pca_data["Species"] = y

print("Original Dataset:")
print(data.head())

print("\nPCA-Transformed Dataset:")
print(pca_data.head())

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)