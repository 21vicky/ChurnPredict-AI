
import pandas as pd

# Load original dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("========== ORIGINAL DATA ==========")
print("Shape:", df.shape)

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing TotalCharges
print("\n========== MISSING TOTAL CHARGES ==========")
print(df["TotalCharges"].isnull().sum())

# Inspect missing records
missing_records = df[df["TotalCharges"].isnull()]

print("\n========== MISSING RECORDS ==========")
print(
    missing_records[
        ["customerID", "tenure", "MonthlyCharges",
         "TotalCharges", "Churn"]
    ]
)

# Check tenure of missing records
print("\n========== MISSING RECORD TENURE ==========")
print(missing_records["tenure"].value_counts())

# Remove customerID because it is an identifier
df.drop(columns=["customerID"], inplace=True)

# Remove records with missing TotalCharges
df.dropna(subset=["TotalCharges"], inplace=True)

print("\n========== CLEANED DATA ==========")
print("Shape:", df.shape)

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv(
    "data/cleaned_churn.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
