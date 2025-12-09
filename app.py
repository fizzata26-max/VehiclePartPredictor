import streamlit as st
import pandas as pd
import joblib

# Load model + encoders
model = joblib.load("model.pkl")
part_encoder = joblib.load("part_encoder.pkl")
material_encoder = joblib.load("material_encoder.pkl")

# ------------------------------  
# PAGE CONFIG  
# ------------------------------
st.set_page_config(page_title="Vehicle Part Reusability Prediction",
                   page_icon="🚗",
                   layout="centered")

# ------------------------------  
# CUSTOM CSS STYLING  
# ------------------------------
st.markdown("""
<style>

/* Remove default Streamlit padding */
.block-container {
    padding-top: 0 !important;
}

main .block-container {
    padding-top: 0 !important;
}

/* FIX for Streamlit top cutoff (add space above title) */
#root > div:nth-child(1) {
    padding-top: 40px !important;
}

/* Title Styling */
.title {
    font-size: 40px;
    text-align: center;
    font-weight: bold;
    color: white;
    margin-top: 25px;  /* ADD THIS */
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 17px;
    color: #bbbbbb;
    margin-bottom: 25px;
}

/* Card */
.card {
    background-color: #1e1e1e;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.6);
    margin-bottom: 20px;
}

/* Prediction box */
.pred-box {
    background: #2b5876;
    color: white;
    padding: 18px;
    text-align: center;
    border-radius: 12px;
    font-size: 22px;
    font-weight: bold;
    margin-top: 20px;
}

</style>

""", unsafe_allow_html=True)



# ------------------------------  
# HEADER  
# ------------------------------
st.markdown("<div class='title'>🚗 Vehicle Part Reusability Score Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Enter the vehicle and part details below to get an accurate reusability score.</div>", unsafe_allow_html=True)

# ------------------------------  
# INPUT CARD  
# ------------------------------
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        Age_of_Vehicle = st.slider("Age of Vehicle (years)", 0, 50, 5)
        Mileage = st.number_input("Mileage (km)", 0, 500000, 10000)
        Accident_Severity = st.slider("Accident Severity (0–10)", 0, 10, 2)
        Rust_Level = st.slider("Rust Level (0–10)", 0, 10, 1)

    with col2:
        Repair_History_Count = st.number_input("Repair History Count", 0, 50, 0)
        Part_Type_text = st.selectbox("Part Type", part_encoder.classes_)
        Material_Quality_text = st.selectbox("Material Quality", material_encoder.classes_)
        Condition_Score = st.slider("Condition Score (0–10)", 0, 10, 5)
        Usage_Frequency = st.number_input("Usage Frequency", 0, 200, 50)

    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------  
# CONVERT TEXT → ENCODED VALUES  
# ------------------------------
Part_Type = part_encoder.transform([Part_Type_text])[0]
Material_Quality = material_encoder.transform([Material_Quality_text])[0]

# Form final input dataframe
input_df = pd.DataFrame({
    "Age_of_Vehicle": [Age_of_Vehicle],
    "Mileage": [Mileage],
    "Accident_Severity": [Accident_Severity],
    "Rust_Level": [Rust_Level],
    "Repair_History_Count": [Repair_History_Count],
    "Part_Type": [Part_Type],
    "Material_Quality": [Material_Quality],
    "Condition_Score": [Condition_Score],
    "Usage_Frequency": [Usage_Frequency]
})

# ------------------------------  
# PREDICT BUTTON  
# ------------------------------
if st.button("🔍 Predict Reusability Score", use_container_width=True):
    result = model.predict(input_df)[0]
    score = round(result, 2)

    st.markdown(f"<div class='pred-box'>Predicted Reusability Score: ⭐ {score}</div>", 
                unsafe_allow_html=True)

# Footer
st.markdown("<br><p style='text-align:center; color:gray;'>Developed with ❤️ using Streamlit</p>",
            unsafe_allow_html=True)






