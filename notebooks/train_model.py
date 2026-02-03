import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import re
import os

# 1. Load Dataset
data_path = "dataset/synthetic_employee_data.csv"
if not os.path.exists(data_path):
    print(f"Error: {data_path} not found. Run generate_data.py first.")
    exit()

df = pd.read_csv(data_path)
print("Dataset Loaded. Shape:", df.shape)

# 2. Preprocessing
def clean_text(text):
    """
    Basic text cleaning: lowercase, remove special chars
    """
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)  # Keep only letters and spaces
    return text

print("Preprocessing text...")
df['clean_text'] = df['text_feedback'].apply(clean_text)

# 3. Split Data
X = df['clean_text']
y = df['detected_emotion']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature Extraction (TF-IDF)
print("Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=1000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Model Training (Logistic Regression)
print("Training model...")
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# 6. Evaluation
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Save Model & Vectorizer
os.makedirs("models", exist_ok=True)
with open("models/emotion_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and Vectorizer saved to 'models/' directory.")
