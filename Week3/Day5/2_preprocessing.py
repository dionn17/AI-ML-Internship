import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset
data = pd.read_csv("Week3/Day5/Iris.csv")

print("Missing Values:")
print(data.isnull().sum())

data.fillna(data.mean(numeric_only=True), inplace=True)

print("\nDuplicates before:", data.duplicated().sum())

data = data.drop_duplicates()

print("Duplicates after:", data.duplicated().sum())

# Encode categorical column
encoder = LabelEncoder()
data["species"] = encoder.fit_transform(data["species"])

X = data.drop("species", axis=1)
y = data["species"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("\nPreprocessed Data:")
print(X_scaled.head())