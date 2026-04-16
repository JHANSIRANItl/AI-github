from flask import Flask, request, render_template_string
import joblib
import re

app = Flask(__name__)

# Load the trained model and vectorizer
model = joblib.load('emotion_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Preprocess function (same as in training)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    return text

# HTML template
html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Emotion Prediction</title>
</head>
<body>
    <h1>Emotion Prediction Tool</h1>
    <form method="POST">
        <label for="text">Enter text to analyze:</label><br>
        <textarea name="text" id="text" rows="5" cols="50" required></textarea><br><br>
        <input type="submit" value="Predict Emotion">
    </form>
    {% if prediction %}
        <h2>Predicted Emotion: {{ prediction }}</h2>
    {% endif %}
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    if request.method == 'POST':
        text = request.form['text'].strip()
        if text:
            processed_text = preprocess_text(text)
            vectorized_text = vectorizer.transform([processed_text])
            prediction = model.predict(vectorized_text)[0]
    return render_template_string(html_template, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)