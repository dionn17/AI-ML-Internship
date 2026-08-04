import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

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

param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_split": [2, 4, 6],
    "min_samples_leaf": [1, 2, 3]
}

dt = DecisionTreeClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

# Train
grid_search.fit(X_train, y_train)

print("========== GridSearchCV Results ==========")

print("\nParameters Tested:")
print(param_grid)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Score:")
print(grid_search.best_score_)