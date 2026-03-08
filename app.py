
import streamlit as st
import pickle

model = pickle.load(open("model.pkl","rb"))

st.title("AI Sentiment Analysis App")

user_input = st.text_area("Enter a sentence")

if st.button("Predict"):
    prediction = model.predict([user_input])[0]
    st.success(f"Prediction: {prediction}")
