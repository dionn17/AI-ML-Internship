import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("Week3/Day5_Capstoneproject/Iris.csv")

print("First 5 Rows:")
print(data.head())

print("\nShape:", data.shape)

print("\nInformation:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum())

print("\nStatistics:")
print(data.describe())

data = data.drop_duplicates()
data = data.fillna(data.mean(numeric_only=True))

encoder = LabelEncoder()
data["Species"] = encoder.fit_transform(data["Species"])

X = data.drop(["Id", "Species"], axis=1)
y = data["Species"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

selector = SelectKBest(score_func=f_classif, k=2)
X = selector.fit_transform(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}

scores = {}

print("\nModel Accuracies:")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    scores[name] = acc
    print(name, ":", round(acc * 100, 2), "%")

best_name = max(scores, key=scores.get)
print("\nBest Model:", best_name)

# Hyperparameter Tuning
if best_name == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42)
    params = {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4, 5, None]
    }

elif best_name == "KNN":
    model = KNeighborsClassifier()
    params = {
        "n_neighbors": [3, 5, 7, 9]
    }

else:
    model = SVC()
    params = {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"]
    }

grid = GridSearchCV(model, params, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

# Evaluation
prediction = best_model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, prediction))

print("\nClassification Report:")
print(classification_report(y_test, prediction))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction))

joblib.dump(best_model, "iris_model.pkl")
print("\nModel Saved Successfully!")

new_data = [[5.1, 3.5, 1.4, 0.2]]
new_data = scaler.transform(new_data)
new_data = selector.transform(new_data)

result = best_model.predict(new_data)

print("\nPrediction:")

if result[0] == 0:
    print("Iris-setosa")
elif result[0] == 1:
    print("Iris-versicolor")
else:
    print("Iris-virginica")