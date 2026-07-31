import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("Week3/Day3/Iris.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

# Cross Validation
for name, model in models.items():

    # 5-Fold Cross Validation
    cv5 = cross_val_score(model, X, y, cv=5)

    # 10-Fold Cross Validation
    cv10 = cross_val_score(model, X, y, cv=10)

    print("=" * 45)
    print(name)

    print("5-Fold Scores :", cv5)
    print("Average 5-Fold Accuracy :", round(cv5.mean(), 4))

    print()

    print("10-Fold Scores:", cv10)
    print("Average 10-Fold Accuracy:", round(cv10.mean(), 4))