import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------
# Load trained model
# ---------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("best_model.pkl")
    return model

model = load_model()

st.title("💰 Expense Prediction App")
st.write("Enter transaction details to predict the amount.")

# ---------------------------------------------------
# User Inputs
# ---------------------------------------------------

category = st.selectbox(
    "Category",
    ["Food", "Transportation", "Other"]
)

note = st.text_input("Note", "Example: Dinner, Snacks, Metro")

income_expense = st.selectbox(
    "Income / Expense",
    ["Income", "Expense"]
)

# ---------------------------------------------------
# Simple Encoding (must match training encoding)
# ---------------------------------------------------

category_map = {
    "Food": 0,
    "Other": 1,
    "Transportation": 2
}

income_expense_map = {
    "Expense": 0,
    "Income": 1
}

# NOTE encoding placeholder (because notes vary)
# In production you should save the LabelEncoder
note_map = {
    "Brownie": 0,
    "Dinner": 1,
    "Metro": 2,
    "Snacks": 3,
    "From vicky": 4,
    "From dad": 5,
    "Pizza": 6,
    "To lended people": 7
}

note_encoded = note_map.get(note, 0)

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

if st.button("Predict Amount"):

    input_data = pd.DataFrame([{
        "Category": category_map[category],
        "Note": note_encoded,
        "Income/Expense": income_expense_map[income_expense]
    }])

    prediction = model.predict(input_data)[0]

    st.success(f"💵 Predicted Amount: ₹ {prediction:.2f}")