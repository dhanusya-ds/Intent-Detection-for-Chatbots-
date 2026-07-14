import nltk
import pandas as pd
import string
import re
import emoji
import spacy

#required source
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

#1 read dataset
df = pd.read_csv("reviews.csv")

print(df)
print("------------------------------------------------------")


#2 take only text(review) column
reviews = df["Review"]
print(reviews)
print("------------------------------------------------------")

#3 lowercase - Normalization
text = reviews[0]

print("Before:")
print(text)

text = text.lower()
print("After:")
print(text)
print("------------------------------------------------------")

#4 split one sentence into words - Tokenization
from nltk.tokenize import word_tokenize

text1 = reviews[1]
tokens = word_tokenize(text1)
print("Tokenization:",tokens)
print("------------------------------------------------------")


#5 remove punctuation
tokens = [ 
    word
    for word in tokens
    if word not in string.punctuation
]
print("Punctuation removed:",tokens)
print("------------------------------------------------------")

#6 remove stop words
from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))
tokens = [
    word
    for word in tokens
    if word not in stop_words
]

print(tokens)
print("------------------------------------------------------")

#7 stemming - reducing the words to their roots - 
'''instead : playing played plays
use : play
'''
from nltk.stem import PorterStemmer
#for a new line
stemmer = PorterStemmer()
stemmed = [
    stemmer.stem(word)
    for word in tokens
]
print("Stemmed words:",stemmed) #not a dictionary word
print("------------------------------------------------------")

#8 Lemmatization - convert word in dictionary form
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
lemma = [
    lemmatizer.lemmatize(word)
    for word in tokens
]

print("Lemmatized:",lemma)
print("------------------------------------------------------")
print(lemmatizer.lemmatize("families"))

print("------------------------------------------------------")

#9 remove numbers & special characters
clean = re.sub(r'[^a-zA-Z\s]','', text)
print("Removed spcl char & nums:",clean)
print("------------------------------------------------------")

#10 remove emoji
text = "The flower is colorful❤️"
print(text)
print("Emoji Removed:",emoji.replace_emoji(text, replace=""))
print("------------------------------------------------------")

#11 SpaCy Lemmatization
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
for token in doc:
    print(token.text, "->", token.lemma_)

