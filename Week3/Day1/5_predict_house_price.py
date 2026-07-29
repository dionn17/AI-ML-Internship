import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Week3/Day1/house_prices.csv")

# Features and Target
X = df[['Area', 'Bedrooms', 'Bathrooms', 'Age']]
y = df['Price']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict prices
predictions = model.predict(X_test)

# Display Actual and Predicted values for at least 5 records
results = pd.DataFrame({
    "Actual Value": y_test.values,
    "Predicted Value": predictions.round(2)
})

print("\nHouse Price Prediction\n")
print(results.head(5))