# app.py
import json
import random
from datetime import date, timedelta

import streamlit as st
import pandas as pd

from inference import load_pipeline, predict_one
from data_utils import load_artifact
from uitomodel import encode_ui_input


# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(page_title="SmartPremium", layout="centered")
import time
random.seed(int(time.time()))


# --------------------------------------------------
# Load artifacts
# --------------------------------------------------
pipeline = load_pipeline("models/final_pipeline.pkl")

with open("artifacts/ui_schema.json", "r", encoding="utf-8") as f:
    ui_schema = json.load(f)

with open("artifacts/categorical_options.json", "r", encoding="utf-8") as f:
    categorical_options = json.load(f)

model_features = load_artifact("artifacts/input_columns.pkl")


# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def random_number(col: str) -> float:
    ranges = {
        "Age": (18, 80),
        "Annual Income": (10000, 200000),
        "Number of Dependents": (0, 5),
        "Health Score": (0, 100),
        "Previous Claims": (0, 5),
        "Vehicle Age": (0, 20),
        "Credit Score": (300, 900),
        "Insurance Duration": (1, 10),
    }
    low, high = ranges.get(col, (0, 100))
    return float(random.randint(low, high))


def random_date() -> date:
    return date.today() - timedelta(days=random.randint(0, 5 * 365))


def random_text(col: str) -> str:
    if col == "Customer Feedback":
        return random.choice(["Poor", "Average", "Good"])
    return ""


# --------------------------------------------------
# 🔑 Initialize defaults ONCE (CRITICAL FIX)
# --------------------------------------------------
if "ui_defaults" not in st.session_state:
    st.session_state.ui_defaults = {}

    for col, kind in ui_schema.items():
        if kind == "number":
            st.session_state.ui_defaults[col] = random_number(col)

        elif kind == "categorical":
            st.session_state.ui_defaults[col] = random.choice(
                categorical_options[col]
            )

        elif kind == "date":
            st.session_state.ui_defaults[col] = random_date()

        elif kind == "text":
            st.session_state.ui_defaults[col] = random_text(col)


# --------------------------------------------------
# UI
# --------------------------------------------------
st.title("SmartPremium – Insurance Premium Prediction")
st.markdown(
    "Enter the policy and customer details below to predict the insurance premium."
)

# Optional UX improvement
if st.button("🎲 Randomize Inputs"):
    del st.session_state.ui_defaults
    st.rerun()


# --------------------------------------------------
# Input form
# --------------------------------------------------
with st.form("prediction_form"):
    ui_inputs = {}
    col1, col2 = st.columns(2)

    for i, (col, kind) in enumerate(ui_schema.items()):
        with col1 if i % 2 == 0 else col2:

            if kind == "number":
                ui_inputs[col] = st.number_input(
                    col,
                    value=st.session_state.ui_defaults[col]
                )

            elif kind == "categorical":
                options = categorical_options[col]
                default_index = options.index(
                    st.session_state.ui_defaults[col]
                )
                ui_inputs[col] = st.selectbox(
                    col,
                    options,
                    index=default_index
                )

            elif kind == "date":
                ui_inputs[col] = st.date_input(
                    col,
                    value=st.session_state.ui_defaults[col]
                )

            elif kind == "text":
                ui_inputs[col] = st.text_area(
                    col,
                    value=st.session_state.ui_defaults[col]
                )

    submitted = st.form_submit_button("Predict Premium")


# --------------------------------------------------
# Prediction
# --------------------------------------------------
if submitted:
    encoded_input = encode_ui_input(ui_inputs, model_features)
    pred = predict_one(encoded_input, pipeline)
    st.success(f"💰 **Predicted Premium: ₹{pred:,.2f}**")
