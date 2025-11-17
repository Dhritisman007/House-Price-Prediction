import streamlit as st
import joblib
import numpy as np

# Load model and column data
model = joblib.load("house_price_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Extract actual values from training
bhk_options = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
bath_options = [1, 2, 3, 4, 5, 6, 7]
location_options = sorted([
    '1st Block Jayanagar', '7th Phase JP Nagar', 'Whitefield',
    'Marathahalli', 'Electronic City', 'Rajaji Nagar', 'HSR Layout',
    'Hebbal', 'Indira Nagar', 'Banashankari', 'Bellandur', 'Yelahanka',
    'Thanisandra', 'Sarjapur', 'Kundalahalli', 'Hoodi', 'Varthur', 
    'Brookefield', 'Kalena Agrahara', 'Hennur Road'
])  # You can expand this list based on training

# Streamlit UI
st.set_page_config(page_title="Bangalore House Price Prediction", layout="centered")
st.title("🏠 Bangalore House Price Prediction")

st.write("Enter the house details below:")

# Inputs
sqft = st.slider("Total Square Feet", min_value=500, max_value=5000, value=1000, step=50)
bhk = st.selectbox("Number of Bedrooms (BHK)", bhk_options, index=2)
bath = st.selectbox("Number of Bathrooms", bath_options, index=1)
location = st.selectbox("Location", location_options)

# Prediction
if st.button("Predict Price"):
    x = np.zeros(len(model_columns))
    x[model_columns.get_loc('total_sqft')] = sqft
    x[model_columns.get_loc('bath')] = bath
    x[model_columns.get_loc('bhk')] = bhk
    if location in model_columns:
        loc_index = model_columns.get_loc(location)
        x[loc_index] = 1

    prediction = model.predict([x])[0]
    st.success(f"💰 Estimated Price: ₹ {round(prediction, 2)} Lakhs")
