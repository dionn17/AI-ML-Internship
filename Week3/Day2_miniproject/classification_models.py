import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("Week3/Day2_miniproject/stud_data.csv")

df.drop_duplicates(inplace=True)
df.fillna(df.mode().iloc[0], inplace=True)

# Create Pass/Fail column
df["Total"] = df["MathScore"] + df["ReadingScore"] + df["WritingScore"]
df["Result"] = np.where(df["Total"] >= 150, "Pass", "Fail")

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# Features and Target
X = df.drop("Result", axis=1)
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train models
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

best_model = None
best_accuracy = 0

print("Model Performance\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)

    print(name, ":", round(accuracy * 100, 2), "%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

print("\nBest Model:", best_model.__class__.__name__)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")

new_student = [[31, 1, 6, 90, 85, 80, 82, 81, 243]]

new_student = scaler.transform(new_student)

result = best_model.predict(new_student)

if result[0] == 1:
    print("\nPrediction for New Student: Pass")
else:
    print("\nPrediction for New Student: Fail")