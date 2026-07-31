import pandas as pd
from sklearn.model_selection import train_test_split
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

for name, model in models.items():

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print("=" * 40)
    print(name)
    print("Training Accuracy :", round(train_acc, 4))
    print("Testing Accuracy  :", round(test_acc, 4))

    if train_acc > 0.98 and test_acc < train_acc - 0.10:
        print("Model Status: Overfitting")
    elif train_acc < 0.80 and test_acc < 0.80:
        print("Model Status: Underfitting")
    else:
        print("Model Status: Good Fit")