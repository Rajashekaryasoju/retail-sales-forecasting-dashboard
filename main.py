import pandas as pd
from predictions import predict

print("=" * 50)
print("Retail Sales Forecasting")
print("=" * 50)

csv_file = input("Enter test CSV file path: ")

try:
    df = pd.read_csv(csv_file)

    print("\nInput Data")
    print(df.head())

    predictions = predict(df)

    df["Predicted_Sales"] = predictions

    df.to_csv("predictions.csv", index=False)

    print("\nPrediction completed successfully.")
    print("Output saved as predictions.csv")

    print("\nFirst 5 Predictions")
    print(df.head())

except FileNotFoundError:
    print("CSV file not found.")

except Exception as e:
    print("Error:", e)