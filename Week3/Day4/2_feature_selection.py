import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

data = pd.read_csv("Week3/Day4/Iris.csv")

print("Dataset:")
print(data.head())

data = data.drop("Id", axis=1)

X = data.drop("Species", axis=1)
y = data["Species"]

selector = SelectKBest(score_func=f_classif, k='all')
selector.fit(X, y)

feature_scores = pd.DataFrame({
    "Feature": X.columns,
    "Score": selector.scores_
})

feature_scores = feature_scores.sort_values(by="Score", ascending=False)

print("\nFeature Scores:")
print(feature_scores)

print("\nMost Important Feature:")
print(feature_scores.iloc[0])

print("\nLeast Important Feature:")
print(feature_scores.iloc[-1])