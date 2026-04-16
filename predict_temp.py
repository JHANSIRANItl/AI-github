import joblib
import re

model = joblib.load('emotion_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

text = 'i am stressed'
processed = preprocess_text(text)
vectorized = vectorizer.transform([processed])
prediction = model.predict(vectorized)[0]
print(f'Predicted emotion for "{text}": {prediction}')