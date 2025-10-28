import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Page config
st.set_page_config(page_title="Painkiller Risk Dashboard", layout="wide")

# Load data
df = pd.read_csv("Indianized_Prescription_Data.csv")

# Feature engineering
df["Painkiller Ratio"] = df["Painkiller Prescriptions"] / df["Total Prescriptions"]
df["Avg Cost per Painkiller"] = df["Total Painkiller Cost"] / df["Painkiller Prescriptions"]
df["High Risk Label"] = df["High Risk"].map({"Yes": 1, "No": 0})

# Sidebar filters
with st.sidebar.expander("🔍 Filter Options", expanded=True):
    states = st.multiselect("Select State(s)", df["State"].unique())
    specialties = st.multiselect("Select Specialty", df["Specialty"].unique())
    risk_filter = st.selectbox("High Risk Filter", ["All", "Yes", "No"])

# Apply filters
filtered_df = df.copy()
if states:
    filtered_df = filtered_df[filtered_df["State"].isin(states)]
if specialties:
    filtered_df = filtered_df[filtered_df["Specialty"].isin(specialties)]
if risk_filter != "All":
    filtered_df = filtered_df[filtered_df["High Risk"] == risk_filter]

# Header
st.markdown("""
# 💊 Painkiller Prescription Risk Dashboard
Analyze, visualize, and predict high-risk prescribers using AI-powered insights.
""")

# Metrics
total_prescribers = len(df)
high_risk_count = df[df["High Risk"] == "Yes"].shape[0]
avg_cost = df["Avg Cost per Painkiller"].mean()

col1, col2, col3 = st.columns(3)
col1.metric("Total Prescribers", total_prescribers)
col2.metric("High-Risk Cases", high_risk_count)
col3.metric("Avg Cost per Painkiller", f"₹{avg_cost:,.2f}")

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 Visualizations", "📋 Data Table", "🤖 Prediction"])

with tab1:
    st.subheader("Painkiller Ratio Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(filtered_df["Painkiller Ratio"], bins=25, color='skyblue', ax=ax1)
    st.pyplot(fig1)

    st.subheader("Top Prescribers by Painkiller Ratio")
    top_prescribers = filtered_df.sort_values(by="Painkiller Ratio", ascending=False).head(10)
    st.dataframe(top_prescribers[["Prescriber Name", "State", "Specialty", "Painkiller Ratio"]])

    st.subheader("Average Cost per Painkiller")
    fig2, ax2 = plt.subplots()
    sns.barplot(x="Avg Cost per Painkiller", y="Prescriber Name", data=top_prescribers, palette="viridis", ax=ax2)
    st.pyplot(fig2)

with tab2:
    st.subheader("Filtered Data Sample")
    st.dataframe(filtered_df)

with tab3:
    st.subheader("Predict High-Risk Prescriber")

    # Encode categorical features
    df_encoded = pd.get_dummies(df[["Specialty", "State", "Total Painkiller Cost", "Painkiller Prescriptions", "High Risk Label"]], drop_first=True)
    X = df_encoded.drop("High Risk Label", axis=1)
    y = df_encoded["High Risk Label"]

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Prediction input
    input_state = st.selectbox("State", df["State"].unique())
    input_specialty = st.selectbox("Specialty", df["Specialty"].unique())
    input_cost = st.number_input("Total Painkiller Cost", min_value=0.0, help="Enter the total cost billed for painkillers")
    input_prescriptions = st.number_input("Painkiller Prescriptions", min_value=1, help="Enter the number of painkiller prescriptions")

    # Prepare input for prediction
    input_dict = {
        "Total Painkiller Cost": input_cost,
        "Painkiller Prescriptions": input_prescriptions
    }
    for col in X.columns:
        if col.startswith("State_"):
            input_dict[col] = 1 if col == f"State_{input_state}" else 0
        elif col.startswith("Specialty_"):
            input_dict[col] = 1 if col == f"Specialty_{input_specialty}" else 0

    input_df = pd.DataFrame([input_dict])

    # Predict
    if st.button("Predict Risk"):
        with st.spinner("Predicting risk level..."):
            prediction = model.predict(input_df)[0]
            st.success("🟥 High Risk" if prediction == 1 else "🟩 Not High Risk")

# Footer
st.markdown("---")
st.markdown("© 2025 Saravanan.S | Built with ❤️ using Streamlit")
