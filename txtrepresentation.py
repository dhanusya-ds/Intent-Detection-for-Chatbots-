#1 bag of words, 2 CountVectorizer

from sklearn.feature_extraction.text import CountVectorizer

text = [ 
    "Maths is tough subject",
    "Many students hate Maths Subject",
    "Students hate Maths Teacher"
]

cv = CountVectorizer()
result = cv.fit_transform(text)
print(cv.get_feature_names_out())
print(result.toarray())
print("------------------------------------------------------")

#3 TF-IDF
# common word appears many time - TF
# rare word appears - IDF
#high score - imp words, low score - common words

from sklearn.feature_extraction.text import TfidfVectorizer
text =[
    "I love coffe",
    "I like pizza",
    "I love rose"
]

tfidf = TfidfVectorizer()
result = tfidf.fit_transform(text)
print(tfidf.get_feature_names_out())
print(result.toarray())
print("------------------------------------------------------")

#4 one-hot encoding
from sklearn.preprocessing import OneHotEncoder

data = [
    ["Apple"],
    ["orange"],
    ["banana"]
]

encoder = OneHotEncoder(sparse_output = False)
result = encoder.fit_transform(data)
print(result)
print("------------------------------------------------------")

#5 N-grams 
#Unigram (single word)

from sklearn.feature_extraction.text import CountVectorizer
text = ["It creates separate binary columns"]
print("Unigran")
cv = CountVectorizer(ngram_range=(1,1))
result = cv.fit_transform(text)
print(cv.get_feature_names_out())
print(result.toarray())

print("------------------------------------------------------")

print("Bigram")
cv = CountVectorizer(ngram_range=(2,2))
result = cv.fit_transform(text)
print(cv.get_feature_names_out())
print(result.toarray())
print("------------------------------------------------------")

print("Trigram")
cv = CountVectorizer(ngram_range=(3,3))
result = cv.fit_transform(text)
print(cv.get_feature_names_out())
print(result.toarray())
print("------------------------------------------------------")

#unigram + bigram together
print("unigram + bigram")
cv = CountVectorizer(ngram_range=(1,2))
result = cv.fit_transform(text)
print(cv.get_feature_names_out())
print(result.toarray())