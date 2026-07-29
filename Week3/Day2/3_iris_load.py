import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("Week3/Day2/Iris.csv")    

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nFeature Names:")
print(df.columns[:-1].tolist())   

print("\nTarget Classes:")
print(df.iloc[:, -1].unique())

X = df.iloc[:, :-1]      
y = df.iloc[:, -1]       

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Feature Shape:", X_train.shape)
print("Testing Feature Shape:", X_test.shape)
print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)