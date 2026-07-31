import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

data = pd.read_csv("Week3/Day3_miniproject/Iris.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = []

print("="*70)
print("MACHINE LEARNING MODEL COMPARISON")
print("="*70)


for name, model in models.items():

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)


    cv_score = cross_val_score(model, X, y, cv=10).mean()

    results.append([
        name,
        round(train_acc,4),
        round(test_acc,4),
        round(cv_score,4)
    ])

    print("\n" + "="*70)
    print(name)
    print("="*70)

    print("Training Accuracy :", round(train_acc,4))
    print("Testing Accuracy  :", round(test_acc,4))
    print("10-Fold CV Score  :", round(cv_score,4))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, test_pred))

    print("\nClassification Report")
    print(classification_report(y_test, test_pred))


comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Training Accuracy",
        "Testing Accuracy",
        "10-Fold CV Score"
    ]
)

print("\n")
print("="*70)
print("COMPARISON TABLE")
print("="*70)

print(comparison)

best_model = comparison.sort_values(
    by="10-Fold CV Score",
    ascending=False
).iloc[0]

print("\n")
print("="*70)
print("BEST MODEL")
print("="*70)

print("Recommended Model :", best_model["Model"])
print("Cross Validation Score :", best_model["10-Fold CV Score"])

print("\nReason:")
print("This model achieved the highest cross-validation score")
print("while maintaining excellent testing accuracy.")
print("Hence, it is expected to generalize better on unseen data.")