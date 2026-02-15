import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import numpy as np

# Load your trained model and tokenizer
model = load_model("hate_speech_lstm.h5")
tokenizer = joblib.load("tokenizer.pkl")

# Parameters (must match training)
max_len = 100
label_map = {0: "Hate Speech", 1: "Offensive Language", 2: "Neutral"}

# Streamlit UI
st.title("Hate Speech Detection (LSTM)")
st.write("Enter a tweet or text below to check if it contains hate speech, offensive language, or is neutral.")

# User input
user_input = st.text_area("Enter text:")

if st.button("Predict"):
    if user_input.strip() != "":
        # Preprocess → tokenize → pad
        seq = tokenizer.texts_to_sequences([user_input])
        padded = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')

        # Predict
        pred = model.predict(padded)
        pred_class = np.argmax(pred, axis=1)[0]
        confidence = round(np.max(pred) * 100, 2)

        # Show result
        st.success(f"Prediction: {label_map[pred_class]} (Confidence: {confidence}%)")

        # Show probability distribution
        st.write("Class probabilities:")
        for i, prob in enumerate(pred[0]):
            st.write(f"{label_map[i]}: {round(prob*100, 2)}%")
    else:
        st.warning("Please enter some text.")