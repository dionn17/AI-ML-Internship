import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Week3/Day1_miniproject/california_housing.csv")

print("Dataset Loaded Successfully!\n")

print("First 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Input Features
X = df.drop("HousePrice", axis=1)

# Target Variable
y = df["HousePrice"]

print("\nSelected Features:")
print(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("-----------------------------")
print("Mean Absolute Error :", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error  :", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error :", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2 Score :", r2_score(y_test, y_pred))

sample_records = X_test.head(10)
sample_predictions = model.predict(sample_records)

print("\nSample Predictions")
for i, price in enumerate(sample_predictions):
    print(f"Record {i+1}: {price:.3f}")

results = sample_records.copy()
results["Actual Price"] = y_test.head(10).values
results["Predicted Price"] = sample_predictions

results.to_csv("Week3/Day1_miniproject/HousePricePredictions.csv", index=False)
print("\nPredictions saved as 'HousePricePredictions.csv'")