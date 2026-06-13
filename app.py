import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Set page configuration
st.set_page_config(
    page_title="ValueCar | Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Main Background & Font */
    html, body, [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 20% 30%, #111827 0%, #030712 100%);
        font-family: 'Outfit', sans-serif;
        color: #f3f4f6;
    }
    
    /* Header Styling */
    .app-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }
    .app-subtitle {
        font-size: 1.1rem;
        color: #9ca3af;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Glassmorphic Container Cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.8rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        margin-bottom: 1.5rem;
    }
    
    .glass-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #38bdf8;
        border-bottom: 1px solid rgba(56, 189, 248, 0.2);
        padding-bottom: 0.5rem;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Input Elements Adjustments */
    div[data-baseweb="select"], div[data-baseweb="input"] {
        background-color: rgba(31, 41, 55, 0.5) !important;
        border-radius: 8px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    
    /* Button Customization */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        border: none;
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        padding: 0.75rem 1rem;
        border-radius: 12px;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.6);
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
    }
    
    /* Result Display Card */
    .result-container {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.15) 0%, rgba(139, 92, 246, 0.15) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(99, 102, 241, 0.2);
        animation: pulse 3s infinite alternate;
    }
    
    .result-price {
        font-size: 3.2rem;
        font-weight: 800;
        color: #10b981;
        margin: 0.5rem 0;
        text-shadow: 0 0 20px rgba(16, 185, 129, 0.4);
    }
    
    .result-price-inr {
        font-size: 1.3rem;
        color: #a7f3d0;
        font-weight: 400;
        letter-spacing: 1px;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Subtle Animations */
    @keyframes pulse {
        0% { transform: scale(1); box-shadow: 0 8px 32px 0 rgba(99, 102, 241, 0.15); }
        100% { transform: scale(1.01); box-shadow: 0 8px 32px 0 rgba(99, 102, 241, 0.3); }
    }
</style>
""", unsafe_allow_html=True)

# Main Title & Subtitle
st.markdown("<div class='app-title'>🚗 ValueCar</div>", unsafe_allow_html=True)
st.markdown("<div class='app-subtitle'>Predict the fair market value of any used car instantly using our advanced Machine Learning pipeline</div>", unsafe_allow_html=True)

# Helper function to load model components
@st.cache_resource
def load_model_components():
    model_path = os.path.join("Models", "model.pkl")
    prep_path = os.path.join("Models", "preprocessor.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(prep_path):
        return None, None
        
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(prep_path, "rb") as f:
        preprocessor = pickle.load(f)
        
    return model, preprocessor

model, preprocessor = load_model_components()

# Sidebar: Model Performance & Information
with st.sidebar:
    st.markdown("<h2 style='color:#38bdf8; font-weight:600;'>📊 Model Insights</h2>", unsafe_allow_html=True)
    st.markdown("""
    Our valuation engine runs a hyperparameter-tuned **Gradient Boosting Regressor** that fits 13 vehicle dimensions to historical sales.
    """)
    
    st.markdown("<hr style='border:1px solid rgba(255,255,255,0.05);'>", unsafe_allow_html=True)
    
    # Model Specs Metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="R² Score (Test)", value="92.62%")
    with col2:
        st.metric(label="Max Depth", value="5")
        
    st.metric(label="Estimators", value="1000")
    st.metric(label="Error metric (MAE)", value="₹ 66,762")
    
    st.markdown("<hr style='border:1px solid rgba(255,255,255,0.05);'>", unsafe_allow_html=True)
    st.markdown("<h3>💡 Quick Guide</h3>", unsafe_allow_html=True)
    st.info("""
    1. Fill in the **Basic Details** and **Technical Specs**.
    2. Click **Estimate Selling Price**.
    3. Get an instant, AI-driven valuation.
    """)

# Check if model loaded successfully
if model is None or preprocessor is None:
    st.error("🚨 Model files not found! Please run the retraining script to compile the files.")
    st.stop()

# Define categorized unique list for inputs (sorted alphabetically for UX)
companies = sorted([
    'Maruti', 'Skoda', 'Honda', 'Hyundai', 'Toyota', 'Ford', 'Renault', 'Mahindra',
    'Tata', 'Chevrolet', 'Datsun', 'Jeep', 'Mercedes-Benz', 'Mitsubishi', 'Audi',
    'Volkswagen', 'BMW', 'Nissan', 'Lexus', 'Jaguar'
])
fuels = ['Diesel', 'Petrol', 'LPG', 'CNG']
seller_types = ['Individual', 'Dealer', 'Trustmark Dealer']
transmissions = ['Manual', 'Automatic']
owners = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth Owner']

# Creating a gorgeous layout with columns
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='glass-header'>📋 Basic Information</div>", unsafe_allow_html=True)
    
    # Grid for basic details
    col_basic_1, col_basic_2 = st.columns(2)
    with col_basic_1:
        company = st.selectbox("Manufacturer / Company", companies)
        year = st.slider("Year of Manufacture", min_value=1994, max_value=2026, value=2015, step=1)
        fuel = st.selectbox("Fuel Type", fuels)
    with col_basic_2:
        transmission = st.selectbox("Transmission Type", transmissions)
        owner = st.selectbox("Ownership Status", owners)
        seller_type = st.selectbox("Seller Type", seller_types)
        
    km_driven = st.number_input("Kilometers Driven", min_value=100, max_value=1000000, value=50000, step=5000)
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='glass-header'>⚙️ Technical Specifications</div>", unsafe_allow_html=True)
    
    col_tech_1, col_tech_2 = st.columns(2)
    with col_tech_1:
        engine = st.number_input("Engine Capacity (CC)", min_value=600, max_value=4000, value=1200, step=100)
        max_power = st.number_input("Max Power (BHP)", min_value=30.0, max_value=500.0, value=85.0, step=5.0)
        seats = st.selectbox("Number of Seats", [2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0], index=2)
    with col_tech_2:
        mileage = st.slider("Mileage (km/l or km/kg)", min_value=5.0, max_value=40.0, value=18.0, step=0.5)
        torque = st.number_input("Engine Torque (Nm)", min_value=30.0, max_value=1000.0, value=150.0, step=10.0)
        torque_rpm = st.number_input("Torque RPM", min_value=500.0, max_value=8000.0, value=2000.0, step=100.0)
        
    st.markdown("</div>", unsafe_allow_html=True)

# Prediction execution triggered by user action
st.markdown("<div style='max-width: 400px; margin: 1.5rem auto 0 auto;'>", unsafe_allow_html=True)
predict_clicked = st.button("🔮 Estimate Selling Price")
st.markdown("</div>", unsafe_allow_html=True)

if predict_clicked:
    # Build dataframe matching the exact preprocessor expected input
    input_data = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'torque': torque,
        'torque_rpm': torque_rpm,
        'company': company
    }])
    
    try:
        # Preprocess using the ColumnTransformer
        processed_input = preprocessor.transform(input_data)
        
        # Predict using the model
        predicted_price = model.predict(processed_input)[0]
        
        # Format prices beautifully
        if predicted_price < 10000:
            predicted_price = 10000 # Floor limit for a running car
            
        # Display the result
        st.markdown("<div class='result-container'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #ffffff; margin:0;'>Estimated Valuation</h3>", unsafe_allow_html=True)
        
        # Formatting for Lakhs vs thousands
        if predicted_price >= 100000:
            lakhs_price = predicted_price / 100000
            st.markdown(f"<div class='result-price'>₹ {lakhs_price:.2f} Lakhs</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='result-price'>₹ {predicted_price:,.0f}</div>", unsafe_allow_html=True)
            
        # Standard Indian Format
        formatted_price_inr = f"₹ {predicted_price:,.0f}"
        st.markdown(f"<div class='result-price-inr'>({formatted_price_inr})</div>", unsafe_allow_html=True)
        st.markdown("<p style='color: #9ca3af; font-size: 0.9rem; margin-top: 1rem;'>Valuation is based on standard market trends, wear & tear, specifications, and dealer markup margins.</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Prediction failed with error: {e}")
        st.info("Ensure the inputs are within logical ranges.")
