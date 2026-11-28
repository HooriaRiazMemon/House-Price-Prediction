
import streamlit as st
import pandas as pd
import joblib

# Load model and columns
model = joblib.load("random_forest_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Load dataset for default values
df = pd.read_csv(
    r"C:\Users\LENOVO\Desktop\house_prediction_DtCleaning\house_prediction_DtCleaning\train_cleaned.csv",
    keep_default_na=False
)

features = df.drop(columns=["SalePrice", "Id"])

# Page design
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Enter your house details to estimate its price.")

st.divider()

st.subheader("Property Details")

quality = st.slider("Overall House Quality", 1, 10, 5)
living_area = st.number_input("Living Area (sq ft)", 300, 5000, 1500)
basement = st.number_input("Basement Area (sq ft)", 0, 3000, 800)
second_floor = st.number_input("Second Floor Area (sq ft)", 0, 3000, 500)
finished_basement = st.number_input("Finished Basement Area (sq ft)", 0, 2000, 400)

if st.button("Predict House Price", type="primary"):

    # Create typical sample house
    house = features.median(numeric_only=True).to_dict()

    for col in features.select_dtypes(include=["str", "object"]).columns:
        house[col] = features[col].mode()[0]

    # Replace selected values
    house["OverallQual"] = quality
    house["GrLivArea"] = living_area
    house["TotalBsmtSF"] = basement
    house["2ndFlrSF"] = second_floor
    house["BsmtFinSF1"] = finished_basement

    # Prepare model input
    input_df = pd.DataFrame([house])
    input_df["MSSubClass"] = input_df["MSSubClass"].astype(str)

    input_df = pd.get_dummies(input_df, dtype=int)
    input_df = input_df.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_df)[0]

    st.success("Prediction Generated Successfully!")
    st.metric("Estimated House Price", f"${prediction:,.2f}")

st.caption("Note: This is an estimated price, not a guaranteed market valuation.")
