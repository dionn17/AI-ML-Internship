import pandas as pd

df = pd.read_csv("Week3/Day1/california_housing.csv") 

# Display dataset information
print("Dataset Information:")
print(df.info())

# Display first 10 rows
print("\nFirst 10 Rows:")
print(df.head(10))

# Display feature names
print("\nFeature Names:")
print(df.columns[:-1].tolist())   

# Display target column
print("\nTarget Column:")
print(df.iloc[:, -1])             