import pandas as pd

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("\nFIRST 5 RECORDS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())