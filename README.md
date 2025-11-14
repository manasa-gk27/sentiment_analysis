📌 Sentiment Analysis using Machine Learning

This is a beginner-friendly Sentiment Analysis project using Python, scikit-learn, TF-IDF, and Naive Bayes.
It classifies text into Positive or Negative sentiment.

The dataset contains 200+ labeled sentences (100 positive + 100 negative), making it perfect for training a simple but accurate ML model.

🚀 Features

Classifies text as Positive or Negative

Uses TF-IDF vectorization

Trains a Naive Bayes classifier

Interactive user input to test sentiment

Beginner-friendly, perfect for learning ML basics

📁 Project Structure
sentiment_analysis/
│
├── main.py
├── data.csv
└── README.md

📊 Dataset

The dataset (data.csv) contains 200+ sentences labeled as:

positive

negative

Example:

text,label
I love this product,positive
This made my day,positive
Worst thing ever,negative
I hate this,negative

🛠️ Requirements

Install the required libraries:

pip install pandas scikit-learn


Python version: 3.8+

🧠 How the Model Works

Reads the dataset

Converts text to numerical features using TF-IDF

Splits into training/testing sets

Trains a Multinomial Naive Bayes classifier

Predicts sentiment for custom user input

Displays accuracy score

▶️ How to Run

Open the project in VS Code

Open terminal and ensure you’re in the project folder

Activate virtual environment (if you created one):

venv\Scripts\activate   # Windows
source venv/bin/activate # Mac/Linux


Run the Python file:

python main.py


Enter a sentence to test the sentiment.
Type exit to quit.

🌟 Future Improvements

Add GUI (Tkinter) for easy interaction

Create a Web App (Streamlit)

Expand dataset for better accuracy

Use advanced NLP models like LSTM or BERT

🏆 Why This Project Is Great for Beginners

Easy to understand and implement

Popular ML project for learning NLP

Looks good on GitHub & LinkedIn portfolio

Demonstrates ML workflow from dataset to prediction