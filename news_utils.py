import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
stop_Words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
import requests
from bs4 import BeautifulSoup
# ----------------------------
# Load Dataset
# ----------------------------

news = pd.read_csv("data/datanews_cleaned.csv")

# ----------------------------
# Load TF-IDF objects
# ----------------------------

tfidf = pickle.load(open("data/3_tfidf_vectorizer_similarity.pkl", "rb"))
tfidf_matrix = pickle.load(open("data/3_tfidf_matrix_similarity.pkl", "rb"))

# ----------------------------
# Load ML Models
# ----------------------------

svm_model = pickle.load(open("data/6_svm_model.pkl", "rb"))
logistic_model = pickle.load(open("data/6_logistic_model.pkl", "rb"))
nb_model = pickle.load(open("data/6_nb_model.pkl", "rb"))

# ----------------------------
# Cosine Similarity Matrix
# ----------------------------

similarity_matrix = cosine_similarity(tfidf_matrix)

# -----------------------------
# clean text
# -----------------------------
def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)

    words = text.split()

    words = [w for w in words if w not in stop_Words]
    words = [w for w in words if len(w) > 2]

    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)

# ----------------------------
# Recommendation Function
# ----------------------------

def recommend_news(index, num_recommendations=5):

    similarity_scores = list(enumerate(similarity_matrix[index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    top_articles = similarity_scores[1:num_recommendations + 1]

    indices = [i[0] for i in top_articles]

    return news.iloc[indices].reset_index(drop=True)


# ----------------------------
# Search Function
# ----------------------------

def search_news(query, num_results=5):

    query = clean_text(query)

    query_vec = tfidf.transform([query])

    similarity_scores = cosine_similarity(query_vec, tfidf_matrix)

    scores = list(enumerate(similarity_scores[0]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    top_articles = scores[:num_results]

    indices = [i[0] for i in top_articles]

    return news.iloc[indices]


# ----------------------------
# Category Prediction
# ----------------------------

def predict_category(text, model="svm"):

    vec = tfidf.transform([text])

    if model == "svm":
        prediction = svm_model.predict(vec)

    elif model == "logistic":
        prediction = logistic_model.predict(vec)

    else:
        prediction = nb_model.predict(vec)

    return prediction[0]



import requests
from bs4 import BeautifulSoup

def extract_news_data(url):

    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, "html.parser")

        # Headline
        headline = soup.find("h1")
        headline = headline.get_text() if headline else ""

        # Description (meta tag)
        description = soup.find("meta", attrs={"name": "description"})
        description = description["content"] if description else ""

        # Content
        paragraphs = soup.find_all("p")
        content = " ".join([p.get_text() for p in paragraphs])

        return headline, description, content

    except:
        return "", "", ""