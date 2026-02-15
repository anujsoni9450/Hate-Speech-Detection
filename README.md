# Hate Speech Detection using LSTM

This project demonstrates an end-to-end workflow for detecting hate speech and offensive language using a Long Short-Term Memory (LSTM) neural network. It includes both the **training pipeline (Jupyter Notebook)** and a **deployment-ready Streamlit app**.

---

## 📂 Project Structure


---

## 🚀 Features
- Preprocessing pipeline: tokenization, padding, stopword removal.
- LSTM-based deep learning model for text classification.
- Three output classes: **Hate Speech**, **Offensive Language**, **Neutral**.
- Interactive **Streamlit app** for real-time predictions.
- Jupyter Notebook showcasing **EDA, training, and evaluation**.

---

## ⚙️ Installation
Clone the repository and install dependencies:

```bash
git clone https://github.com/yourusername/hate-speech-detection.git
cd hate-speech-detection
pip install -r requirements.txt

📊 Running the Jupyter Notebook

jupyter notebook hate_speech_detection.ipynb

🌐 Running the Streamlit App
streamlit run app.py

🧾 Requirements
Main libraries used:
- streamlit
- tensorflow
- joblib
- pandas
- numpy
- scikit-learn
- nltk
- matplotlib
- seaborn
- wordcloud
- jupyter

📌 Notes
- The trained model (hate_speech_lstm.h5) and tokenizer (tokenizer.pkl) are required to run the Streamlit app.
- If you want to retrain, use the Jupyter Notebook and save new model/tokenizer files


✨ Demo
- Paste any tweet or sentence into the Streamlit app.
- Get predictions with confidence scores.
- View probability distribution across all classes.

