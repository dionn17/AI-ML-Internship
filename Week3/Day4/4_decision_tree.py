import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("Week3/Day4/Iris.csv")

data = data.drop("Id", axis=1)

X = data.drop("Species", axis=1)
y = data["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

default_accuracy = accuracy_score(y_test, y_pred)

print("Default Accuracy:", default_accuracy)

cv_score = cross_val_score(model, X, y, cv=5)

print("Cross Validation Scores:", cv_score)
print("Average Cross Validation Score:", cv_score.mean())

tuned_model = DecisionTreeClassifier(
    max_depth=3,
    min_samples_split=4,
    random_state=42
)

tuned_model.fit(X_train, y_train)

y_pred_tuned = tuned_model.predict(X_test)

tuned_accuracy = accuracy_score(y_test, y_pred_tuned)

print("\nTuned Accuracy:", tuned_accuracy)

tuned_cv = cross_val_score(tuned_model, X, y, cv=5)

print("Tuned Cross Validation Scores:", tuned_cv)
print("Average Tuned Cross Validation Score:", tuned_cv.mean())