# ---------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------

import streamlit as st
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="SVR Diabetes Prediction",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 SVR Diabetes Prediction App")
st.markdown("Support Vector Regression using Streamlit")

st.markdown("---")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

diabetes = load_diabetes()

X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = pd.Series(diabetes.target)

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------
# SCALING (VERY IMPORTANT FOR SVR)
# ---------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------
# TRAIN SVR MODEL
# ---------------------------------------------------

model = SVR(kernel="rbf")
model.fit(X_train_scaled, y_train)

# ---------------------------------------------------
# PREDICTION + EVALUATION
# ---------------------------------------------------

y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ---------------------------------------------------
# SHOW METRICS
# ---------------------------------------------------

st.header("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric("Mean Squared Error", f"{mse:.2f}")
col2.metric("R² Score", f"{r2:.2f}")

# ---------------------------------------------------
# DATA PREVIEW
# ---------------------------------------------------

st.header("📂 Dataset Preview")
st.dataframe(X.head())

# ---------------------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------------------

st.header("📈 Actual vs Predicted")

chart_data = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

st.line_chart(chart_data)

# ---------------------------------------------------
# USER INPUT PREDICTION
# ---------------------------------------------------

st.header("🔮 Predict Diabetes Progression")

st.write("Enter feature values:")

input_data = []

cols = st.columns(5)

for i, feature in enumerate(diabetes.feature_names):
    value = cols[i % 5].number_input(
        feature,
        value=float(X[feature].mean())
    )
    input_data.append(value)

if st.button("Predict"):

    input_array = np.array(input_data).reshape(1, -1)

    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)

    st.success(f"Predicted Disease Progression: {prediction[0]:.2f}")

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")
st.markdown("### 🚀 Built with Streamlit + SVR + Scikit-learn")