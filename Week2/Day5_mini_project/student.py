import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("Week2/Day5_mini_project/studentdataset.csv")

# Create Average column
df["Average"] = (
    df["Mark1"] +
    df["Mark2"] +
    df["Mark3"] +
    df["Mark4"] +
    df["Mark5"]
) / 5

# Create Pass/Fail column
df["Result"] = df["Average"].apply(lambda x: "Pass" if x >= 50 else "Fail")

# Display dataset
print("Dataset")
print(df)

# Features
X = df[["Mark1","Mark2","Mark3","Mark4","Mark5"]]

# Target
y = df["Result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

# Predict new students
new_students = pd.DataFrame({
    "Mark1":[80,40],
    "Mark2":[82,45],
    "Mark3":[78,42],
    "Mark4":[85,38],
    "Mark5":[81,40]
})

prediction = model.predict(new_students)

print("\nPrediction for New Students:")
print(prediction)