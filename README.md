# Intent Detection for Chatbots using Machine Learning and NLP

## Project Overview

This project demonstrates how to build a simple **Intent Detection System** using **Machine Learning** and **Natural Language Processing (NLP)**.

The model predicts a user's intent from a text message, enabling a chatbot to understand user requests and respond appropriately.

This project is developed for learning purposes and covers the complete Machine Learning workflow from dataset loading to prediction.

---

## Problem Statement

Develop a machine learning model that identifies the user's intent from a text message.

The chatbot classifies messages into one of the following intents:

- Book Ticket
- Order Food
- Cancel Order
- Track Order
- Check Balance
- Customer Support

---

## Dataset

The dataset contains two columns:

| Column | Description |
|----------|-------------|
| message | User message |
| intent | Intent category |

Example:

| message | intent |
|---------|---------|
| Book a train ticket to Chennai | Book Ticket |
| I want a pizza | Order Food |
| Cancel my booking | Cancel Order |
| Where is my parcel? | Track Order |
| Show my account balance | Check Balance |
| I need help | Customer Support |

---

## Project Workflow

```
Problem Statement
        ↓
Dataset Collection
        ↓
Load Dataset
        ↓
Understand Dataset
        ↓
Data Cleaning
        ↓
Text Preprocessing
        ↓
Convert Text to Numbers
        ↓
Train-Test Split
        ↓
Train Machine Learning Models
        ↓
Evaluate Models
        ↓
Predict New Messages
```

---

## NLP Techniques Used

- Lowercase Conversion
- Remove Punctuation
- Tokenization
- Stopword Removal
- Lemmatization

---

## Feature Extraction

- CountVectorizer (Bag of Words)

or

- TF-IDF Vectorizer

---

## Machine Learning Models

- Multinomial Naive Bayes
- Logistic Regression

---

## Evaluation Metrics

- Accuracy Score
- Classification Report

---

## Project Structure

```
Intent-Detection/
│
├── intents.csv
│
├── problem.py
│
├── requirements.txt
│
└── README.md
```

---

## Required Libraries

- pandas
- nltk
- scikit-learn

Install dependencies:

```bash
pip install pandas nltk scikit-learn
```

---

## Run the Project

```bash
python problem.py
```

---

## Sample Input

```
Book two train tickets to Chennai
```

### Output

```
Predicted Intent:
Book Ticket
```

---

## Learning Outcomes

By completing this project, you will learn:

- Loading datasets using Pandas
- Understanding and cleaning text data
- Text preprocessing using NLP
- Feature extraction using CountVectorizer and TF-IDF
- Splitting data into training and testing sets
- Training Machine Learning models
- Evaluating model performance
- Predicting intents from new user messages

---

## Future Improvements

- Add more intent categories
- Increase dataset size
- Save the trained model using Pickle
- Build a Streamlit web application
- Integrate with a chatbot interface

---
