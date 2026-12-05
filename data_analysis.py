
import pandas as pd

# Step 1: Load original dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Step 2: Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Step 3: Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Step 4: Remove duplicate records if any
df = df.drop_duplicates()

# Step 5: Check missing values
print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum().sum())

# Step 6: Check duplicate records
print("\nDUPLICATES AFTER CLEANING")
print(df.duplicated().sum())

# Step 7: Check dataset shape
print("\nCLEANED DATASET SHAPE")
print(df.shape)

# Step 8: Save cleaned dataset
df.to_csv("data/cleaned_customer_churn.csv", index=False)

print("\nCleaned dataset saved successfully!")
