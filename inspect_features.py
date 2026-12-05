
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_customer_churn.csv")

# Identify numerical columns
numerical = df.select_dtypes(include=["int64", "float64"])

# Identify categorical columns
categorical = df.select_dtypes(include=["object", "str"])

print("NUMERICAL COLUMNS:")
print(numerical.columns.tolist())

print("\nCATEGORICAL COLUMNS:")
print(categorical.columns.tolist())

print("\nNUMERICAL COUNT:", len(numerical.columns))
print("CATEGORICAL COUNT:", len(categorical.columns))
