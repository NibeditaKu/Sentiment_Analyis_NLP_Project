import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "review": [
        "I love this product",
        "This is the worst item ever",
        "Amazing experience, very happy",
        "I hate it, totally useless",
        "Best purchase of my life",
        "Terrible quality, not good"
    ],
    "sentiment": [1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Split
X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# TF-IDF
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Test accuracy
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict new sentence
text = input("Enter a review: ")
text_vec = vectorizer.transform([text])
prediction = model.predict(text_vec)

if prediction[0] == 1:
    print("Sentiment: Positive 😊")
else:
    print("Sentiment: Negative 😡")

 