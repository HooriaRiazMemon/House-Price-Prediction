# House Price Prediction

## About the Project

House Price Prediction is a machine learning project that aims to estimate house prices based on different property features. The project uses the Ames Housing Dataset to understand how different factors, such as house quality, living area, basement area and other features, affect property prices.

The main goal is to analyze housing data, train machine learning models and develop a simple web application where users can enter house details and get an estimated price.

## Project Features

- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Data visualization
- Correlation analysis
- Machine learning model training
- Model evaluation and comparison
- House price prediction
- Interactive web application using Streamlit

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Dataset

The project uses the Ames Housing Dataset, which contains 1,460 records and 81 columns. SalePrice is the target variable used to predict the selling price of a house.

## Model Performance

We trained and compared two machine learning models:

| Model | RMSE | R² Score |
|---|---:|---:|
| Linear Regression | $70,497.52 | 0.352 |
| Random Forest Regressor | $29,171.31 | 0.889 |

The Random Forest Regressor performed better than Linear Regression and was selected for the prediction system.

## Web Application

A Streamlit application allows users to enter important house details, including overall quality, living area, basement area and second-floor area, to get an estimated house price.

## How to Run the Project

1. Clone the repository:

   `git clone YOUR_GITHUB_REPOSITORY_URL`

2. Open the project folder:

   `cd House-Price-Prediction`

3. Install the required libraries:

   `pip install -r requirements.txt`

4. Open the folder containing app.py and run:

   `streamlit run app.py`

The application will open in your web browser.

## Conclusion

This project demonstrates how data analysis and machine learning can be used to estimate house prices. The Random Forest model achieved an R² score of 0.889 on the test dataset, showing good predictive performance.

The predicted price is an estimate and should not be considered a guaranteed market value.

Developed as a Machine Learning Capstone Project.
