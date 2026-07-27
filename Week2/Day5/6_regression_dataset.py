import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Week2/Day5/california_housing.csv")

print("First 5 Rows of Dataset:")
print(df.head())

# Features (X) and Target (y)
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Split the dataset into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Display first 10 predictions
print("\nFirst 10 Predictions:")
print(predictions[:10])

# Display the model score (R²)
score = model.score(X_test, y_test)

print("\nModel Score (R²):")
print(score)