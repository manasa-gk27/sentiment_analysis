# main.py - Sentiment Analysis (TF-IDF + Naive Bayes)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

def load_data(path="data.csv"):
    df = pd.read_csv(path)
    df = df.dropna()  # Remove any empty rows
    return df

def train_model(df):
    X = df['text']
    y = df['label']

    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return model, vectorizer, acc

def interactive_loop(model, vectorizer):
    print("\nType a sentence and press Enter. Type 'exit' to quit.")
    while True:
        s = input("You: ")
        if s.strip().lower() == "exit":
            print("Goodbye 👋")
            break
        s_vec = vectorizer.transform([s])
        pred = model.predict(s_vec)[0]
        print("Sentiment:", pred)

if __name__ == "__main__":
    print("Loading data...")
    df = load_data("data.csv")
    print("Training model...")
    model, vectorizer, acc = train_model(df)
    print(f"Model trained. Test Accuracy: {acc:.2f}")
    interactive_loop(model, vectorizer)
