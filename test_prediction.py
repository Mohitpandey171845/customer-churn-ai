
import pandas as pd
import joblib

# Load saved model
model = joblib.load("churn_model.pkl")

# Create sample customer information
customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.70,
    "TotalCharges": 151.65
}

# Convert customer information into DataFrame
customer_df = pd.DataFrame([customer])

# Predict churn
prediction = model.predict(customer_df)[0]

# Calculate churn probability
probability = model.predict_proba(customer_df)[0][1]

# Display result
print("\nCUSTOMER CHURN PREDICTION")

if prediction == 1:
    print("Prediction: Customer may leave")
else:
    print("Prediction: Customer likely to stay")

print(f"Churn Probability: {probability * 100:.2f}%")
