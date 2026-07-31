import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("Week3/Day4/Iris.csv")

data = data.drop("Id", axis=1)

X = data.drop("Species", axis=1)
y = data["Species"]

print("Original Features:")
print(X.head())

selector = SelectKBest(score_func=f_classif, k=2)

X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("\nSelected Features:")
print(selected_features)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_selected)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("\nPCA Transformed Data:")
print(pd.DataFrame(X_pca,
columns=["PC1","PC2"]).head())


X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42
)

baseline_model = DecisionTreeClassifier(random_state=42)

baseline_model.fit(X_train, y_train)

baseline_prediction = baseline_model.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_prediction
)

print("\nBaseline Accuracy:")
print(baseline_accuracy)


parameters = {
    "max_depth":[2,3,4,5,None],
    "min_samples_split":[2,4,6]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameters,
    cv=5
)

grid.fit(X_train,y_train)

best_model = grid.best_estimator_

prediction = best_model.predict(X_test)

final_accuracy = accuracy_score(
    y_test,
    prediction
)

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross Validation Score:")
print(grid.best_score_)

print("\nFinal Accuracy:")
print(final_accuracy)

print("\nComparison")
print("---------------------------")
print("Baseline Accuracy :", baseline_accuracy)
print("Final Accuracy    :", final_accuracy)

print("\nRecommended Model:")
print(best_model)