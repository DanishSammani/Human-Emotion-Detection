import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("emotion_dataset.csv")

# Features and Target
X = df["text"]
y = df["emotion"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

model.fit(X_train_vec, y_train)

# Accuracy
predictions = model.predict(X_test_vec)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Accuracy: {accuracy*100:.2f}%")

# Save
joblib.dump(
    model,
    "emotion_model.pkl"
)

joblib.dump(
    vectorizer,
    "vectorizer.pkl"
)

print("✅ Model Saved Successfully")