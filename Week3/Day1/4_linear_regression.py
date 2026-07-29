import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("Week3/Day1/stud.csv")

# Features and Target
X = df[['Mark1', 'Mark2', 'Mark3', 'Mark4', 'Mark5']]
y = df['Average']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Display results
print("Training Score :", model.score(X_train, y_train))
print("Testing Score  :", model.score(X_test, y_test))
print("R² Score       :", r2_score(y_test, y_pred))
print("MAE            :", mean_absolute_error(y_test, y_pred))
print("MSE            :", mean_squared_error(y_test, y_pred))