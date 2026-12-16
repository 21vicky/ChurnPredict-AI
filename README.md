# ChurnPredict AI – Customer Churn Prediction System

An end-to-end Machine Learning project that analyzes customer behavior, predicts customer churn, and identifies customers who may be at risk of leaving a service.

Built using Python, Scikit-learn, XGBoost, Pandas, and Streamlit.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Understanding which customers are likely to leave helps businesses take proactive retention actions.

**ChurnPredict AI** uses historical customer data to:

- Analyze customer demographics and service usage.
- Explore churn patterns through interactive visualizations.
- Train and compare multiple Machine Learning models.
- Predict individual customer churn probability.
- Identify low, medium, and high-risk customers.
- Perform batch predictions using CSV uploads.

## Features

### 1. Dashboard Overview

- Total customer statistics.
- Churned and retained customer counts.
- Overall churn rate.
- Churn distribution.
- Churn analysis by contract type.
- Churn analysis by tenure.
- Payment method analysis.
- Monthly charges distribution.

### 2. Customer Analytics

- Filter customers by contract type.
- Filter by internet service.
- Analyze customers by tenure.
- Explore customer-level data.
- Download filtered customer records.

### 3. Individual Churn Prediction

- Enter customer information through an interactive form.
- Predict churn probability.
- Classify customers as likely to churn or stay.
- Display risk levels.
- Provide suggested customer retention actions.

### 4. Model Performance

- Compare Logistic Regression, Random Forest, and XGBoost.
- View accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Explore confusion matrix, ROC curve, precision-recall curve, and feature importance.

### 5. Batch Prediction

- Upload CSV files containing 19 model input features.
- Optionally include `customerID`.
- Predict churn for multiple customers.
- View customer-wise churn probability and risk level.
- Download prediction results.

## Machine Learning Models

Three classification algorithms were trained and evaluated.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 72.57% | 49.01% | 79.68% | **60.69%** | **0.8351** | 0.6183 |
| Random Forest | **78.25%** | **61.97%** | 47.06% | 53.50% | 0.8124 | 0.5869 |
| XGBoost | 73.21% | 49.74% | 77.01% | 60.44% | 0.8302 | **0.6433** |

**Selected Model: Logistic Regression**

Logistic Regression was selected based on its highest F1-score among the three evaluated models. XGBoost achieved the highest PR-AUC, while Random Forest achieved the highest accuracy.

The evaluation used an 80/20 stratified train-test split.

## Dataset

**Dataset:** IBM Telco Customer Churn

- Original records: 7,043 customers.
- Original columns: 21.
- Cleaned records: 7,032 customers.
- Model input features: 19.
- Target variable: `Churn`.

The preprocessing stage converts `TotalCharges` into a numeric column, removes records with missing values, and excludes `customerID` from model training.

**Dataset Source:** [IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Development | VS Code, Git, GitHub |

## Project Workflow

The following diagram illustrates the complete workflow, from raw customer data to churn predictions.

```mermaid
flowchart TD
    A["IBM Telco Customer Churn Dataset"] --> B["Exploratory Data Analysis"]
    B --> C["Data Cleaning & Preprocessing"]
    C --> D["Feature Selection & Encoding"]
    D --> E["Stratified Train-Test Split"]

    E --> F["Logistic Regression"]
    E --> G["Random Forest"]
    E --> H["XGBoost"]

    F --> I["Model Evaluation"]
    G --> I
    H --> I

    I --> J["Model Comparison"]
    J --> K["Best Model Selection"]
    K --> L["Save Trained Model using Joblib"]

    L --> M["Streamlit Application"]

    M --> N["Dashboard Overview"]
    M --> O["Customer Analytics"]
    M --> P["Individual Churn Prediction"]
    M --> Q["Batch CSV Prediction"]
    M --> R["Model Performance"]

    P --> S["Churn Probability & Risk Level"]
    Q --> T["Customer-wise Predictions & CSV Download"]
```

### Project Workflow Explanation

1. **Data Collection:** Load the IBM Telco Customer Churn dataset containing customer demographics, services, account information, and churn labels.
2. **Exploratory Data Analysis:** Analyze customer distribution, churn rate, missing values, and relationships between customer features and churn.
3. **Data Preprocessing:** Convert `TotalCharges` into numeric format, handle missing values, and remove the `customerID` identifier.
4. **Feature Preparation:** Separate the target variable from the 19 input features and apply scaling and one-hot encoding through a preprocessing pipeline.
5. **Model Training:** Train Logistic Regression, Random Forest, and XGBoost classifiers using a stratified train-test split.
6. **Model Evaluation:** Compare classification metrics, confusion matrices, ROC-AUC, and PR-AUC.
7. **Model Selection:** Select Logistic Regression based on its highest F1-score among the three evaluated models.
8. **Model Persistence:** Save the trained pipelines using Joblib for reuse in the application.
9. **Application Development:** Build an interactive Streamlit dashboard with analytics, individual prediction, model performance, and batch prediction.
10. **Prediction Output:** Display churn probabilities, predicted classes, risk categories, and downloadable batch results.

## Project Structure

```text
ChurnPredict-AI/
│
├── app.py
├── README.md
├── .gitignore
│
├── data/
│   └── cleaned_churn.csv
│
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   └── best_model.joblib
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── logistic_regression_confusion_matrix.csv
│   ├── model_comparison.csv
│   ├── precision_recall_curve.png
│   ├── random_forest_confusion_matrix.csv
│   ├── roc_curve.png
│   ├── sample_predictions.csv
│   └── xgboost_confusion_matrix.csv
│
├── screenshots/
│   ├── dashboard.png
│   ├── churn_prediction.png
│   └── batch_prediction.png
│
└── src/
    ├── eda.py
    ├── evaluation.py
    ├── prediction.py
    ├── preprocessing.py
    └── train.py
```

*Note: `requirements.txt` should also be present in the project root if you want to use the installation instructions below. It was not included in the staged Git files shown during the initial push, so verify and add it if it is missing.*

## Dashboard Screenshots

### 1. Dashboard Overview

![Dashboard Overview](screenshots/dashboard.png)

### 2. Individual Churn Prediction

![Individual Churn Prediction](screenshots/churn_prediction.png)

### 3. Batch Prediction

![Batch Prediction](screenshots/batch_prediction.png)

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/21vicky/ChurnPredict-AI.git
cd ChurnPredict-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

**Note:** The original raw dataset and sample batch CSV are excluded from GitHub. The cleaned dataset and trained model files are included.

## Model Evaluation

The selected Logistic Regression model achieved:

- ROC-AUC: **0.8351**
- PR-AUC: **0.6183**
- Accuracy: **72.57%**
- Precision: **49.01%**
- Recall: **79.68%**
- F1-score: **60.69%**

These metrics describe performance on the held-out test split used during evaluation. They are not a guarantee of performance on future customer data.

## Future Improvements

- Hyperparameter tuning and cross-validation.
- Improved model calibration and prediction thresholds.
- Explainable AI using SHAP.
- Real-time customer churn monitoring.
- Database integration.
- Automated customer retention recommendations.
- Deployment to a cloud platform.

## Author

**Vignesh U.**

GitHub: [@21vicky](https://github.com/21vicky)

Project Repository: [ChurnPredict-AI](https://github.com/21vicky/ChurnPredict-AI)

---

*Day 25 – 30 Days AI/ML Project Challenge*

**Built with Python and Machine Learning.**