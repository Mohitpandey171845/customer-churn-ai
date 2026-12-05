
import pandas as pd

# Customer information
customers = {
    "Name": ["Rahul", "Amit", "Priya", "Sneha", "Karan"],
    "Age": [25, 32, 28, 45, 36],
    "MonthlyCharges": [1500, 2000, 1200, 2500, 1800],
    "Tenure": [12, 24, 6, 48, 18],
    "Churn": ["No", "Yes", "No", "No", "Yes"]
}

# Convert dictionary into a DataFrame
df = pd.DataFrame(customers)

# Display customer data
print("\nCUSTOMER DATASET")
print(df)

# Display basic information
print("\nDATASET INFORMATION")
print(df.info())

# Calculate average monthly charges
print("\nAVERAGE MONTHLY CHARGES")
print(df["MonthlyCharges"].mean())

# Count customers who left
print("\nCHURN COUNT")
print(df["Churn"].value_counts())
