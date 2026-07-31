import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("Week3/Day3/Iris.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))

    test_acc = accuracy_score(y_test, model.predict(X_test))

    # 10-Fold Cross Validation
    cv_score = cross_val_score(model, X, y, cv=10).mean()

    results.append([
        name,
        round(train_acc, 4),
        round(test_acc, 4),
        round(cv_score, 4)
    ])

comparison = pd.DataFrame(results,
                          columns=[
                              "Model",
                              "Training Accuracy",
                              "Testing Accuracy",
                              "10-Fold CV Score"
                          ])

print("\nModel Comparison\n")
print(comparison)