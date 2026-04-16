import tkinter as tk
from tkinter import messagebox
import joblib
import re

# Load the trained model and vectorizer
model = joblib.load('emotion_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Preprocess function (same as in training)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    return text

# Function to predict emotion
def predict_emotion():
    text = text_entry.get("1.0", tk.END).strip()
    if not text:
        messagebox.showwarning("Input Error", "Please enter some text.")
        return
    processed_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([processed_text])
    prediction = model.predict(vectorized_text)[0]
    result_label.config(text=f"Predicted Emotion: {prediction}")

# Create the main window
root = tk.Tk()
root.title("Emotion Prediction UI")
root.geometry("400x300")

# Text entry
tk.Label(root, text="Enter text to analyze:").pack(pady=10)
text_entry = tk.Text(root, height=5, width=40)
text_entry.pack(pady=5)

# Predict button
predict_button = tk.Button(root, text="Predict Emotion", command=predict_emotion)
predict_button.pack(pady=10)

# Result label
result_label = tk.Label(root, text="Predicted Emotion: ", font=("Arial", 12))
result_label.pack(pady=10)

# Run the application
root.mainloop()