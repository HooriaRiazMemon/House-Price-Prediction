
import pandas as pd
import joblib

# Load trained model and columns
model = joblib.load("random_forest_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Load original dataset to get default values
df = pd.read_csv(
    r"C:\Users\LENOVO\Desktop\house_prediction_DtCleaning\house_prediction_DtCleaning\train_cleaned.csv",
    keep_default_na=False
)

# Prepare one sample house using typical dataset values
house = df.drop(columns=["SalePrice", "Id"]).median(numeric_only=True).to_dict()

# Add categorical columns using most common values
for col in df.drop(columns=["SalePrice", "Id"]).select_dtypes(include=["object"]).columns:
    house[col] = df[col].mode()[0]

print("\n===== HOUSE PRICE PREDICTION =====")

house["OverallQual"] = int(input("House Quality (1-10): "))
house["GrLivArea"] = float(input("Living Area (sq ft): "))
house["TotalBsmtSF"] = float(input("Basement Area (sq ft): "))
house["2ndFlrSF"] = float(input("Second Floor Area (sq ft): "))
house["BsmtFinSF1"] = float(input("Finished Basement Area (sq ft): "))

# Convert input into DataFrame
input_df = pd.DataFrame([house])

# Match training preprocessing
input_df["MSSubClass"] = input_df["MSSubClass"].astype(str)
input_df = pd.get_dummies(input_df, dtype=int)
input_df = input_df.reindex(columns=model_columns, fill_value=0)

# Predict price
prediction = model.predict(input_df)

print("\n================================")
print("Estimated House Price: $", round(prediction[0], 2))
print("================================")
