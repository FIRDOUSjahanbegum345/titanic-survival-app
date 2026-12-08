import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Prediction App")
st.write("Adjust passenger details below to estimate survival probability using a Decision Tree classifier.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Passenger Ticket Class", [1, 2, 3], help="1 = First Class, 2 = Second Class, 3 = Third Class")
    sex = st.radio("Gender", ["female", "male"], horizontal=True)
with col2:
    age = st.slider("Age (years)", min_value=1, max_value=80, value=28)
    fare = st.slider("Ticket Fare ($)", min_value=0, max_value=500, value=32)

if st.button("Predict Survival Chance", type="primary"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Model file (`model.joblib`) not found. Please make sure it is uploaded to the repository.")
        st.stop()
    except Exception as e:
        st.error(f"Unexpected error loading model: {e}")
        st.stop()

    if age < 0 or fare < 0:
        st.warning("Please enter valid non-negative values for age and fare.")
        st.stop()

    input_data = pd.DataFrame(
        [[pclass, 1 if sex == "female" else 0, age, fare]],
        columns=FEATURES
    )

    probability = model.predict_proba(input_data)[0][1]
    st.metric(label="Estimated Survival Probability", value=f"{probability:.1%}")
    st.caption("Educational demo trained on the historical Titanic dataset. Not intended as real-world advice.")
