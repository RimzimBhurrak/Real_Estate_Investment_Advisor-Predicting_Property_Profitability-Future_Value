import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Data
df = pd.read_csv("india_housing_prices.csv")

st.set_page_config(layout="wide")

st.title("🏠 Real Estate Investment Advisor")

# -------------------------------
# 🔹 SIDEBAR INPUT
# -------------------------------
st.sidebar.header("🔍 Filter & Input")

# Filters
selected_city = st.sidebar.selectbox("Select City", df['City'].unique())
bhk = st.sidebar.slider("BHK", 1, 5, 2)
price = st.sidebar.slider("Max Price (Lakhs)", 10, 500, 100)

filtered_df = df[
    (df['City'] == selected_city) &
    (df['BHK'] >= bhk) &
    (df['Price_in_Lakhs'] <= price)
]

# -------------------------------
# 🔹 USER INPUT
# -------------------------------
st.sidebar.subheader("🏡 Enter Property Details")

size = st.sidebar.number_input("Size (SqFt)", 500, 5000, 1000)
schools = st.sidebar.slider("Nearby Schools", 0, 10, 3)
hospitals = st.sidebar.slider("Nearby Hospitals", 0, 10, 2)
transport = st.sidebar.slider("Transport Access", 0, 5, 2)
security = st.sidebar.selectbox("Security", ["Yes", "No"])

security_val = 1 if security == "Yes" else 0

# -------------------------------
# 🔹 BUSINESS LOGIC
# -------------------------------

median_price = df['Price_in_Lakhs'].median()

# Classification
conditions = [
    price <= median_price,
    bhk >= 2,
    schools > 2,
    security_val == 1,
    transport >= 1
]

score = sum(conditions)

if score >= 4:
    investment = "✅ Good Investment"
else:
    investment = "❌ Not a Good Investment"

# Regression (Future Price)
future_price = price * (1.08 ** 5)

# Confidence
confidence = (score / 5) * 100

# Feature Importance (Rule-Based)
feature_importance = {
    "Price": 30,
    "BHK": 20,
    "Schools": 20,
    "Security": 15,
    "Transport": 15
}

# -------------------------------
# 🔹 OUTPUT
# -------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Investment Decision", investment)

with col2:
    st.metric("Future Price (5 Years)", f"{future_price:.2f} Lakhs")

with col3:
    st.metric("Confidence Score", f"{confidence:.0f}%")

st.progress(int(confidence))

# -------------------------------
# 🔹 FEATURE IMPORTANCE
# -------------------------------
st.subheader("📊 Feature Importance")

fig_imp, ax_imp = plt.subplots()
ax_imp.bar(feature_importance.keys(), feature_importance.values())
plt.title("Feature Importance (Rule-Based)")
st.pyplot(fig_imp)

# -------------------------------
# 🔹 VISUAL INSIGHTS
# -------------------------------
st.subheader("📈 Data Insights")

col4, col5 = st.columns(2)

# Price by City
with col4:
    fig1, ax1 = plt.subplots()
    df.groupby('City')['Price_in_Lakhs'].mean().plot(kind='bar', ax=ax1)
    plt.title("Average Price by City")
    st.pyplot(fig1)

# Size vs Price
with col5:
    fig2, ax2 = plt.subplots()
    sns.scatterplot(x='Size_in_SqFt', y='Price_in_Lakhs', data=df, ax=ax2)
    plt.title("Size vs Price")
    st.pyplot(fig2)

# -------------------------------
# 🔹 HEATMAP
# -------------------------------
st.subheader("🔥 Correlation Heatmap")

numeric_df = df.select_dtypes(include=['int64','float64'])

fig3, ax3 = plt.subplots(figsize=(10,5))
sns.heatmap(numeric_df.corr(), cmap='coolwarm', ax=ax3)
st.pyplot(fig3)

# -------------------------------
# 🔹 FILTERED DATA VIEW
# -------------------------------
st.subheader("📋 Filtered Properties")

st.dataframe(filtered_df.head(10))