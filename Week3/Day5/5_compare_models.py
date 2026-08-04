import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("Week3/Day5/Iris.csv")

encoder = LabelEncoder()
data["Species"] = encoder.fit_transform(data["Species"])

X = data.drop(["Id", "Species"], axis=1)
y = data["Species"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier()
}

results = []

for name, model in models.items():

    start = time.time()

    model.fit(X_train, y_train)

    end = time.time()

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results.append([
        name,
        accuracy,
        end - start
    ])

print("\n========== Model Comparison ==========\n")

print("{:<25} {:<12} {:<15}".format("Model", "Accuracy", "Training Time"))

for r in results:
    print("{:<25} {:.4f} {:<15.6f}".format(r[0], r[1], r[2]))