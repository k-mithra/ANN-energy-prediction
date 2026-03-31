import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pickle

st.title("Power Plant Energy Prediction (ANN)")

# 🔥 Load scaler
scaler = pickle.load(open("scaler.pkl", "rb"))

# 🔥 Model class (EXACT SAME as notebook)
class ANN(nn.Module):
    def __init__(self):
        super(ANN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 6),
            nn.ReLU(),
            nn.Linear(6, 6),
            nn.ReLU(),
            nn.Linear(6, 1)
        )

    def forward(self, x):
        return self.model(x)

# Load model
model = ANN()
model.load_state_dict(torch.load("best_model.pt"))
model.eval()

# Inputs
AT = st.number_input("Temperature (AT)")
V = st.number_input("Vacuum (V)")
AP = st.number_input("Pressure (AP)")
RH = st.number_input("Humidity (RH)")

if st.button("Predict"):
    input_data = np.array([[AT, V, AP, RH]])

    # ⚠️ Apply scaling (VERY IMPORTANT)
    input_scaled = scaler.transform(input_data)

    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    result = model(input_tensor)

    st.success(f"Predicted Energy: {result.item()}")