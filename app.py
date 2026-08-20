import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Travel Analyst", layout="wide")

st.title("✈️ AI Travel Analyst - Flight Price Insights & Model")
st.write(
    "A data-driven solution analyzing flight price drivers and predicting costs using Machine Learning."
)

st.header("1. Exploratory Data Analysis")
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Price by Airline")
    st.image("airline_vs_price.png")

with col2:
    st.subheader("Impact of Stops")
    st.image("stops_vs_price.png")

with col3:
    st.subheader("Price Distribution")
    st.image("price_distribution.png")

st.header("2. Key Insights")
st.write(
    "• **Travel Class & Airline:** Travel class (Economy vs Business) and specific airlines have the strongest influence on flight pricing."
)
st.write(
    "• **Total Stops:** Direct flights and multi-stop flights display distinct price distributions, with stops significantly altering average fare."
)
st.write(
    "• **Distance & Route:** Long-haul routes correlate directly with elevated base ticket prices."
)

st.header("3. Machine Learning Model Summary")
st.write(
    "• **Algorithm Used:** Random Forest Regressor trained on encoded flight features."
)
st.write("• **Target Variable:** Ticket Price (₹)")
st.write("• **Evaluation Metrics:** R² Score and Mean Absolute Error (MAE)")