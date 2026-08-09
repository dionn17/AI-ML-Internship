import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

sentences = [
    "The students are studying machine learning.",
    "She is running quickly in the park.",
    "The cats are playing with their toys.",
    "He studies artificial intelligence every day.",
    "The children were happily playing outside."
]

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

for sentence in sentences:
    tokens = word_tokenize(sentence)
    filtered = [word for word in tokens if word.lower() not in stop_words]
    stems = [stemmer.stem(word) for word in filtered]
    lemmas = [lemmatizer.lemmatize(word) for word in filtered]

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Without Stop Words:", filtered)
    print("Stemming:", stems)
    print("Lemmatization:", lemmas)