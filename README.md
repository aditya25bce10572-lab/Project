# Diabetes Prediction using Machine Learning

## Project Overview
This project implements a machine learning model in Python to predict whether a patient has diabetes based on clinical data. It uses the Pima Indians Diabetes dataset and applies logistic regression with standardized features for classification.

## Dataset
The dataset is publicly available and contains medical diagnostic measurements related to diabetes:
- Source: [Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv)
- Features include pregnancies, glucose level, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age.
- The target column is `Outcome`, indicating diabetes presence (1) or absence (0).

## Technologies Used
- Python 3.x
- pandas for data loading and manipulation
- NumPy for numerical operations
- scikit-learn for preprocessing, logistic regression model, and evaluation metrics

## Installation
1. Clone or download the project files.
2. Install the required packages using pip.

Python program:
# Required modules
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load diabetes dataset
df = pd.read_csv('https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv')

# Display basic information
print(df.head())

# Define predictors and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Data preprocessing (StandardScaler)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict on test data and evaluate
y_pred = model.predict(X_test)
print("Model accuracy:", accuracy_score(y_test, y_pred))

# Make prediction for a new patient sample
# Values should have the same order as columns in the original dataset
sample_df = pd.DataFrame([[6, 148, 72, 35, 0, 33.6, 0.627, 50]], columns=X.columns)
sample_scaled = scaler.transform(sample_df)
prediction = model.predict(sample_scaled)
print("Diabetes prediction for sample:", "Diabetic" if prediction[0] == 1 else "Non Diabetic")

# Show classification report
print('Classification Report:')
print(classification_report(y_test, y_pred))
