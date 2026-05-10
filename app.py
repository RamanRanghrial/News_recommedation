import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from news_utils import clean_text, extract_news_data, news, tfidf_matrix, search_news, predict_category,extract_news_data

# def set_background():

#     st.markdown(
#         """
#         <style>
#         .stApp {
#             background: linear-gradient(rgba(255,255,255,0.7), rgba(255,255,255,0.7)),
#             url("https://images.unsplash.com/photo-1504711434969-e33886168f5c");
#             background-size: cover;
#             background-position: center;
#             background-repeat: no-repeat;
#         }
#         </style>
#         """,
#         unsafe_allow_html=True
#     )

# ---------------------------
# Page Config
# ---------------------------

st.set_page_config(
    page_title="AI News Recommendation System",
    layout="wide"
)
# set_background()

st.title("📰 AI News Recommendation System")

# ---------------------------
# Session State
# ---------------------------

if "selected_index" not in st.session_state:
    st.session_state.selected_index = None

if "search_results" not in st.session_state:
    st.session_state.search_results = None


# ---------------------------
# Similar Article Function
# ---------------------------

def recommend_similar_articles(index, top_n=5):

    similarity_scores = cosine_similarity(
        tfidf_matrix[index], tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[-top_n-1:-1][::-1]

    return news.iloc[similar_indices]


# ---------------------------
# SIMILAR ARTICLE PAGE
# ---------------------------

if st.session_state.selected_index is not None:

    row = news.iloc[st.session_state.selected_index]

    st.subheader(row["headlines"])

    st.write(row["description"])

    st.markdown(f"[Read Full Article]({row['url']})")

    st.write("### Similar Articles")

    similar = recommend_similar_articles(st.session_state.selected_index)

    for _, srow in similar.iterrows():

        if st.button(srow["headlines"], key=f"sim{srow.name}"):

            st.session_state.selected_index = srow.name
            st.rerun()

    if st.button("⬅ Back"):

        st.session_state.selected_index = None
        st.rerun()

    st.stop()


# ---------------------------
# Sidebar Menu
# ---------------------------

menu = st.sidebar.selectbox(
    "Menu",
    [
        "Home",
        "Search News",
        "Category Prediction"
    ]
)


# ---------------------------
# HOME PAGE
# ---------------------------

if menu == "Home":

    st.header("Top News")

    for i in range(min(10, len(news))):

        st.subheader(news.iloc[i]["headlines"])

        st.write(news.iloc[i]["description"])

        st.markdown(
            f"[Read Full Article]({news.iloc[i]['url']})"
        )

        if st.button("Similar Articles", key=f"home{i}"):

            st.session_state.selected_index = i
            st.rerun()

        st.markdown("---")


# ---------------------------
# SEARCH PAGE
# ---------------------------

elif menu == "Search News":

    st.header("Search News")

    query = st.text_input("Enter your search query")

    if st.button("Search"):

        st.session_state.search_results = search_news(query, 5)

    if st.session_state.search_results is not None:

        st.write("### Results")

        for _, row in st.session_state.search_results.iterrows():

            st.subheader(row["headlines"])

            st.write(row["description"])

            st.markdown(
                f"[Read Full Article]({row['url']})"
            )

            if st.button("Similar Articles", key=f"search{row.name}"):

                st.session_state.selected_index = row.name
                st.rerun()

            st.markdown("---")


# ---------------------------
# CATEGORY PREDICTION
# ---------------------------

elif menu == "Category Prediction":

    st.header("🧠 Predict News Category from URL")

    url = st.text_input("Paste News Article URL")

    # model = st.selectbox(
    #     "Choose Model",
    #     ["svm", "logistic", "nb"]
    # )

    model= "svm"
    if st.button("Predict"):

        headline, description, content = extract_news_data(url)

        combined_text = headline + " " + description + " " + content

        if combined_text.strip():

            processed_text = clean_text(combined_text)

            prediction = predict_category(processed_text, model)

            st.success(f"Predicted Category: {prediction}")

        else:
            st.error("Could not extract article text.")