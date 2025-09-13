import streamlit as st
import joblib
import numpy as np

# ----------------------------
# Load the trained best model
# ----------------------------
best_model = joblib.load("best_model.pkl")

# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="Software Effort Estimation", page_icon="💻", layout="centered")

st.title("💻 Software Effort Estimation App")
st.write("This app predicts **software project effort** using the trained ML model (COCOMO dataset).")

# ----------------------------
# Helper function for dropdowns
# ----------------------------
def effort_dropdown(label):
    return st.selectbox(
        label,
        options=[1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Very Low",
            2: "Low",
            3: "Nominal",
            4: "High",
            5: "Very High"
        }[x]
    )

# ----------------------------
# User Inputs for all 16 features
# ----------------------------
st.header("📥 Enter Project Details")

# Cost Drivers (effort multipliers)
rely = effort_dropdown("🔹 RELY – Required Software Reliability")
data = effort_dropdown("🔹 DATA – Database Size")
cplx = effort_dropdown("🔹 CPLX – Product Complexity")
time = effort_dropdown("🔹 TIME – Execution Time Constraint")
stor = effort_dropdown("🔹 STOR – Main Storage Constraint")
virt = effort_dropdown("🔹 VIRT – Virtual Machine Volatility")
turn = effort_dropdown("🔹 TURN – Computer Turnaround Time")
acap = effort_dropdown("🔹 ACAP – Analyst Capability")
aexp = effort_dropdown("🔹 AEXP – Applications Experience")
pcap = effort_dropdown("🔹 PCAP – Programmer Capability")
vexp = effort_dropdown("🔹 VEXP – Virtual Machine Experience")
lexp = effort_dropdown("🔹 LEXP – Language Experience")
modp = effort_dropdown("🔹 MODP – Use of Modern Programming Practices")
tool = effort_dropdown("🔹 TOOL – Use of Software Tools")
sced = effort_dropdown("🔹 SCED – Required Development Schedule")

# Size
kloc = st.number_input("📊 KLOC (Thousands of Lines of Code)", min_value=1.0, max_value=20.0, step=0.5)

# ----------------------------
# Prediction
# ----------------------------
if st.button("🔮 Predict Effort"):
    # Arrange inputs in correct order
    new_data = np.array([[rely, data, cplx, time, stor, virt, turn,
                          acap, aexp, pcap, vexp, lexp, modp, tool, sced, kloc]])

    # Predict effort
    prediction = best_model.predict(new_data)
    effort = np.expm1(prediction)[0]  # reverse log1p transform

    st.success(f"📌 Estimated Effort: **{effort:.2f} Person-Months**")
