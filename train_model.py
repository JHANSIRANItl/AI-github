import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import re

# Load the dataset
def load_data(file_path):
    texts = []
    labels = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if ';' in line:
                text, label = line.rsplit(';', 1)
                texts.append(text.strip())
                labels.append(label.strip())
    return texts, labels

# Preprocess text
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    return text

# Main training function
def train_model():
    # Load data
    texts, labels = load_data('train.txt')

    # Preprocess texts
    texts = [preprocess_text(text) for text in texts]

    # Create DataFrame for easier handling
    df = pd.DataFrame({'text': texts, 'label': labels})

    # Vectorize the text
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['text'])
    y = df['label']

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train the model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {accuracy:.2f}')
    print(classification_report(y_test, y_pred))

    # Save the model and vectorizer (optional)
    import joblib
    joblib.dump(model, 'emotion_model.pkl')
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print('Model and vectorizer saved.')

if __name__ == '__main__':
    train_model()