import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("Week3/Day5/Iris.csv")

print(data.head())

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

print("\n===== Model Results =====")

for name, model in models.items():

    start_time = time.time()

    model.fit(X_train, y_train)

    end_time = time.time()

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel:", name)
    print("Training Time: {:.6f} seconds".format(end_time - start_time))
    print("Accuracy: {:.4f}".format(accuracy))