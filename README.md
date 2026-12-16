# 📊 AI-Powered Customer Churn Prediction System

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to leave a service.

## 🚀 Project Overview

Customer churn is an important challenge for telecom companies. This project uses Machine Learning to analyze customer information and estimate the probability of churn.

The application provides:
- Customer analytics dashboard
- Churn prediction using Logistic Regression
- Model performance evaluation
- REST API using FastAPI
- Interactive dashboard using Streamlit
- Prediction history management

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn, Streamlit |
| Backend API | FastAPI |
| Model Storage | Joblib |
| API Testing | Swagger UI |
| Version Control | Git, GitHub |

## 🧠 Machine Learning Model

**Dataset:** IBM Telco Customer Churn Dataset

- Total records: 7,043
- Input features: 19
- Target variable: Churn
- Data preprocessing: StandardScaler and OneHotEncoder
- Train-test split: 80:20
- Model: Logistic Regression

## 📈 Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 80.55% |
| Precision | 66.00% |
| Recall | 56.00% |
| F1-Score | 60.00% |
| ROC-AUC | 84.21% |

These results are based on the project's held-out test set.

## 📊 Dashboard Features

1. Customer analytics and key metrics
2. Customer churn distribution
3. Churn analysis by contract type
4. Average monthly charges by churn status
5. Model performance metrics
6. Confusion matrix
7. Individual customer churn prediction
8. Prediction history with clear-history functionality

## 🏗️ Project Structure

```text
customer-churn-ai/
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   └── cleaned_customer_churn.csv
│
├── app.py
├── dashboard.py
├── train_model.py
├── save_model.py
├── test_prediction.py
├── churn_model.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Mohitpandey171845/customer-churn-ai.git
cd customer-churn-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the FastAPI server

```bash
uvicorn app:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Streamlit dashboard

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run dashboard.py
```

Dashboard:

```text
http://localhost:8501
```
## Deployment

Deployment is currently in progress.

### Application Components
- Frontend: Streamlit Dashboard
- Backend: FastAPI
- API Documentation: Swagger UI (`/docs`)

Live application links will be added after successful deployment.
## 🔮 Future Improvements

- Docker containerization
- Cloud deployment
- Prediction monitoring
- Improved model performance and threshold tuning
- Persistent prediction history
- Additional Machine Learning models

## 👨‍💻 Author

Developed as a hands-on Machine Learning project to explore data preprocessing, model development, API integration, and interactive dashboard development.