
import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")
print(df["Churn"].value_counts(normalize=True) * 100)

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== EMPTY STRING CHECK ==========")
for column in df.columns:
    empty_count = (
        df[column].astype(str).str.strip().eq("").sum()
    )
    if empty_count > 0:
        print(f"{column}: {empty_count} empty values")

print("\n========== TOTAL CHARGES CHECK ==========")
print("Data type:", df["TotalCharges"].dtype)
print("Empty values:", 
      df["TotalCharges"].astype(str).str.strip().eq("").sum())

print("\n========== CHURN COUNTS ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")
print(
    (df["Churn"].value_counts(normalize=True) * 100).round(2)
)

print("\n========== DUPLICATE CUSTOMER IDS ==========")
print(df["customerID"].duplicated().sum())
