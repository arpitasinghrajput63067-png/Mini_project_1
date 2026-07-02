import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(page_title="Stock Price Prediction", layout="centered")

st.title("📈 Stock Price Prediction System")

df = pd.read_csv("stock_price.csv")

st.subheader("Dataset")
st.dataframe(df)# Input and Output
X = df[["Open", "High", "Low", "Volume"]]
y = df["Close"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)# User Input
st.subheader("Enter Stock Details")

open_price = st.number_input("Open Price",min_value=100,max_value=300)
high_price = st.number_input("High Price", min_value=150,max_value=300)
low_price = st.number_input("Low Price",min_value=150,max_value=300)
volume = st.number_input("Volume",min_value=150,max_value=300)

# Prediction
if st.button("Predict Closing Price"):
    prediction = model.predict([[open_price, high_price, low_price, volume]])
    st.success(f"Predicted Closing Price: {prediction[0]:.2f}")

# Accuracy
st.subheader("Model Accuracy")
st.write(f"R² Score: {accuracy:.2f}")

# Graph
st.subheader("Open Price vs Close Price")

fig, ax = plt.subplots()

ax.scatter(df["Open"], df["Close"], color="blue", label="Data")

ax.plot(df["Open"],
        model.predict(df[["Open", "High", "Low", "Volume"]]),
        color="red",
        label="Regression Line")

ax.set_title("Open Price vs Close Price")
ax.set_xlabel("Open Price")
ax.set_ylabel("Close Price")
ax.grid(True)
ax.legend()

st.pyplot(fig)
