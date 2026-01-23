import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

# Get the project root directory
project_root = Path(__file__).parent.parent

st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction App")
st.write("Enter house details below to predict the price.")

# Load model and encoders
try:
    model_path = project_root / "model" / "model.pkl"
    encoders_path = project_root / "model" / "encoders.pkl"
    
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    
    with open(encoders_path, "rb") as file:
        encoders = pickle.load(file)
    
    st.sidebar.success("Model loaded successfully!")
except FileNotFoundError:
    st.error("Model files not found. Please run train_model.py first.")
    st.stop()

# Create input form
with st.form("prediction_form"):
    st.header("House Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=3, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=0.0, max_value=10.0, value=2.0, step=0.5)
        sqft_living = st.number_input("Square Feet Living", min_value=0, value=2000, step=100)
        sqft_lot = st.number_input("Square Feet Lot", min_value=0, value=8000, step=100)
        floors = st.number_input("Floors", min_value=0.0, max_value=5.0, value=1.0, step=0.5)
        waterfront = st.selectbox("Waterfront", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        view = st.number_input("View", min_value=0, max_value=5, value=0, step=1)
        condition = st.number_input("Condition", min_value=1, max_value=5, value=3, step=1)
        grade = st.number_input("Grade", min_value=1, max_value=15, value=7, step=1)
        sqft_above = st.number_input("Square Feet Above", min_value=0, value=1500, step=100)
    
    with col2:
        sqft_basement = st.number_input("Square Feet Basement", min_value=0, value=0, step=100)
        yr_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000, step=1)
        yr_renovated = st.number_input("Year Renovated", min_value=0, max_value=2025, value=0, step=1)
        zipcode = st.number_input("Zipcode", min_value=0, value=98100, step=1)
        lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=47.5, step=0.01, format="%.6f")
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=-122.2, step=0.01, format="%.6f")
        sqft_living15 = st.number_input("Square Feet Living (15 neighbors)", min_value=0, value=2000, step=100)
        sqft_lot15 = st.number_input("Square Feet Lot (15 neighbors)", min_value=0, value=8000, step=100)
        date = st.text_input("Date (format: YYYYMMDDT000000)", value="20141013T000000")
        house_id = st.number_input("House ID", min_value=0, value=7129300520, step=1)
    
    submitted = st.form_submit_button("Predict Price", use_container_width=True)

if submitted:
    try:
        # Create input dataframe with columns in the same order as training data
        # Order: id, date, bedrooms, bathrooms, sqft_living, sqft_lot, floors, 
        # waterfront, view, condition, grade, sqft_above, sqft_basement, 
        # yr_built, yr_renovated, zipcode, lat, long, sqft_living15, sqft_lot15
        input_data = {
            'id': [house_id],
            'date': [date],
            'bedrooms': [bedrooms],
            'bathrooms': [bathrooms],
            'sqft_living': [sqft_living],
            'sqft_lot': [sqft_lot],
            'floors': [floors],
            'waterfront': [waterfront],
            'view': [view],
            'condition': [condition],
            'grade': [grade],
            'sqft_above': [sqft_above],
            'sqft_basement': [sqft_basement],
            'yr_built': [yr_built],
            'yr_renovated': [yr_renovated],
            'zipcode': [zipcode],
            'lat': [lat],
            'long': [longitude],
            'sqft_living15': [sqft_living15],
            'sqft_lot15': [sqft_lot15]
        }
        
        df_input = pd.DataFrame(input_data)
        
        # Encode categorical columns
        for col, encoder in encoders.items():
            if col in df_input.columns:
                # Handle unseen values
                try:
                    df_input[col] = encoder.transform(df_input[col])
                except ValueError:
                    # If value not seen during training, use the first class
                    df_input[col] = encoder.transform([encoder.classes_[0]])[0]
        
        # Ensure columns are in the correct order (same as training)
        # Load a sample to get the exact column order
        sample_data_path = project_root / "data" / "house_data.csv"
        sample_df = pd.read_csv(sample_data_path, nrows=1)
        feature_columns = [col for col in sample_df.columns if col != 'price']
        df_input = df_input[feature_columns]
        
        # Make prediction
        prediction = model.predict(df_input)[0]
        
        # Display result
        st.success(f"### Predicted House Price: ${prediction:,.2f}")
        
        # Show input summary
        with st.expander("View Input Summary"):
            st.dataframe(df_input.T, use_container_width=True)
            
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        st.exception(e)
