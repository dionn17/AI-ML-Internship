import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("student_performance.csv")

# Clean dataset
df.drop_duplicates(inplace=True)
df.fillna(df.mode().iloc[0], inplace=True)

# Create Pass/Fail column 
df["Total"] = df[["MathScore", "ReadingScore", "WritingScore"]].sum(axis=1)
df["Result"] = np.where(df["Total"] >= 150, "Pass", "Fail")

# Encode categorical columns
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])

# Features and target
X = df.drop("Result", axis=1)
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

accuracy = {
    "Logistic Regression": accuracy_score(y_test, lr_pred),
    "Decision Tree": accuracy_score(y_test, dt_pred),
    "KNN": accuracy_score(y_test, knn_pred)
}

print("\nModel Accuracies")
for model, score in accuracy.items():
    print(f"{model}: {score:.2%}")

best_model = max(accuracy, key=accuracy.get)
print("\nBest Model:", best_model)

# Predict for a new student
new_student = [[70, 80, 75]]
new_student = scaler.transform(new_student)

if best_model == "Logistic Regression":
    prediction = lr.predict(new_student)
elif best_model == "Decision Tree":
    prediction = dt.predict(new_student)
else:
    prediction = knn.predict(new_student)

print("Prediction:", "Pass" if prediction[0] == 1 else "Fail")