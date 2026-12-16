
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/best_model.joblib")


def predict_customers(input_df):

    df = input_df.copy()

    # Remove customerID if provided
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Predict churn
    probabilities = model.predict_proba(df)[:, 1]
    predictions = model.predict(df)

    # Add prediction results
    df["Churn_Probability"] = (
        probabilities * 100
    ).round(2)

    df["Churn_Prediction"] = [
        "Yes" if value == 1 else "No"
        for value in predictions
    ]

    df["Risk_Level"] = pd.cut(
        probabilities,
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low", "Medium", "High"]
    )

    return df


if __name__ == "__main__":

    data = pd.read_csv("data/cleaned_churn.csv")

    sample = data.drop(columns=["Churn"]).head(10)

    results = predict_customers(sample)

    print("\n========== BATCH PREDICTION ==========")
    print(
        results[
            [
                "Churn_Probability",
                "Churn_Prediction",
                "Risk_Level"
            ]
        ]
    )

    results.to_csv(
        "outputs/sample_predictions.csv",
        index=False
    )

    print("\nPredictions saved successfully!")
