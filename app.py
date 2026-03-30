import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")

st.title("🏠 California House Price Predictor")
st.markdown("Host and interact with your ML model to predict house prices!")

@st.cache_resource
def load_or_train_model():
    model_path = 'house_model.pkl'
    # load instantly if saved
    if os.path.exists(model_path):
        return joblib.load(model_path)
    
    # train on startup if not
    csv_path = 'housing.csv'
    if not os.path.exists(csv_path):
        return None
        
    df = pd.read_csv(csv_path)
    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]
    
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ])
    
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    model.fit(X, y)
    
    joblib.dump(model, model_path)
    return model

with st.spinner("Loading AI model from data... (this might take a few seconds on first run)"):
    model = load_or_train_model()

if model is None:
    st.error("⚠️ `housing.csv` not found in the background directory. Please make sure `housing.csv` is in the exact same folder as `app.py`.")
    st.stop()

st.sidebar.header("🏡 Input House Features")

# Inputs
ocean_proximity = st.sidebar.selectbox('Ocean Proximity', ('<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'NEAR BAY', 'ISLAND'))

longitude = st.sidebar.slider('Longitude', -124.3, -114.3, -119.57) 
latitude = st.sidebar.slider('Latitude', 32.5, 42.0, 35.63)

housing_median_age = st.sidebar.slider('Housing Median Age (Years)', 1.0, 52.0, 28.0)
total_rooms = st.sidebar.number_input('Total Rooms', min_value=1.0, max_value=40000.0, value=2635.0)
total_bedrooms = st.sidebar.number_input('Total Bedrooms', min_value=1.0, max_value=6500.0, value=537.0)

population = st.sidebar.number_input('Population', min_value=1.0, max_value=36000.0, value=1425.0)
households = st.sidebar.number_input('Households', min_value=1.0, max_value=6100.0, value=499.0)

median_income = st.sidebar.slider('Median Income (Tens of thousands $)', 0.4999, 15.0001, 3.8)

user_data = {
    'longitude': longitude,
    'latitude': latitude,
    'housing_median_age': housing_median_age,
    'total_rooms': total_rooms,
    'total_bedrooms': total_bedrooms,
    'population': population,
    'households': households,
    'median_income': median_income,
    'ocean_proximity': ocean_proximity
}

df_features = pd.DataFrame(user_data, index=[0])

st.subheader("Your Input Features")
st.write(df_features)

if st.button("Predict Price!", use_container_width=True):
    with st.spinner("Predicting..."):
        prediction = model.predict(df_features)
        formatted_price = f"${prediction[0]:,.2f}"
        
        st.subheader("Predicted Median House Value:")
        st.success(formatted_price)
        st.balloons()
