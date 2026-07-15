#Intent Detection for Chatbots using Machine Learning and Natural Language Processing
import pandas as pd
import string

#text preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

#split train & test
from sklearn.model_selection import train_test_split

#text representation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

#algorithm
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

#metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

#load dataset
df = pd.read_csv("intent_dataset.csv")
print(df.head())

#dataset 

print("Shape:",df.shape)
print("\nInformation:",df.info())
print("\nMissing values:",df.isnull().sum())
print("\nDuplicate values:",df.duplicated().sum())
print("\nIntent Classes:", df["intent"].value_counts())

#data cleaning is no needed

#text preprocesing
stop_words = set(stopwords.words("english"))

lemmatizer = WordNetLemmatizer()

def preprocess(text):

    #lowercase
    text = text.lower()

    #remove punctuation
    text = text.translate(str.maketrans("","", string.punctuation))

    #tokenization
    words = word_tokenize(text)

    #remove stop words
    words = [
        word
        for word in words
        if word not in stop_words
    ]

    #lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]
    return " ".join(words)

df["clean_text"] = df["message"].apply(preprocess)
print(df.head())

#text representation
#TF IDF
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df["clean_text"])
print(X)

#target 
y = df["intent"]

#Training and test
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size =0.2, random_state=42)

#Model 1 Naive Bayes
nb = MultinomialNB()
nb.fit(X_train,y_train)
nb_pred = nb.predict(X_test)

#Metrics 1: Accuracy 
print("Naive Bayes Accuracy")
print(accuracy_score(y_test,nb_pred))

#Metrics 2: Classification report
print(classification_report(y_test,nb_pred))

#Model 2 Logistic Regression
lr = LogisticRegression(max_iter = 1000)
lr.fit(X_train,y_train)
lr_pred = lr.predict(X_test)

#Metrics 1: Accuracy 
print("Logistic Regression")
print(accuracy_score(y_test,lr_pred))

#Metrics 2: Classification report
print(classification_report(y_test,lr_pred))

#prediction
print("---------------------Predicting New Messages--------------------------")
msg = input("Enter a mesage:")
clean_msg = preprocess(msg)
vector = tfidf.transform([clean_msg]) #not use fit_transform() on new ip
prediction = lr.predict(vector)
print("\nPredicted Intent:",prediction[0])


