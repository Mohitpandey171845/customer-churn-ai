
import pandas as pd

from sklearn.model_selection import train_test_split

# Step 1: Load cleaned dataset
df = pd.read_csv("data/cleaned_customer_churn.csv")

# Step 2: Separate features (X)
X = df.drop(columns=["Churn", "customerID"])

# Step 3: Separate target (y)
y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Step 4: Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 5: Display results
print("FEATURES SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION")
print(y_train.value_counts(normalize=True))

print("\nTESTING TARGET DISTRIBUTION")
print(y_test.value_counts(normalize=True))
