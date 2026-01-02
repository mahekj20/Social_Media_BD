import streamlit as st
import feedparser
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter


# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="WordScope – Topic Intelligence",
    page_icon="☁️",
    layout="wide"
)


# ------------------ SIDEBAR ------------------
st.sidebar.title("⚙️ Control Panel")

word_limit = st.sidebar.slider(
    "Word Range",
    min_value=500,
    max_value=5000,
    step=500,
    value=1500
)

cloud_type = st.sidebar.radio(
    "Word Weighting",
    ["TF-IDF (Smart)", "Frequency (Simple)"]
)

bg_color = st.sidebar.selectbox(
    "Word Cloud Background",
    ["white", "black", "lightgrey"]
)

show_table = st.sidebar.checkbox("Show Top Keywords Table", True)


# ------------------ HELPER FUNCTION ------------------
def fetch_reddit_data(topic):
    url = f"https://www.reddit.com/search.rss?q={topic}&sort=hot"
    feed = feedparser.parse(url)
    return [entry.title for entry in feed.entries]


def build_wordcloud(titles, limit):
    full_text = " ".join(titles)
    word_count = len(full_text.split())

    if word_count < limit:
        return None, None, f"⚠️ Only {word_count} words found. Try broader topic."

    if cloud_type == "TF-IDF (Smart)":
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(titles)
        scores = tfidf.sum(axis=0).A1
        words = vectorizer.get_feature_names_out()
        freq_dict = dict(zip(words, scores))
    else:
        freq_dict = Counter(full_text.lower().split())

    wc = WordCloud(
        width=1000,
        height=450,
        background_color=bg_color
    ).generate_from_frequencies(freq_dict)

    top_words = pd.DataFrame(
        sorted(freq_dict.items(), key=lambda x: x[1], reverse=True)[:20],
        columns=["Word", "Score"]
    )

    return wc, top_words, f"✅ {word_count} words processed"


# ------------------ HEADER ------------------
st.markdown(
    """
    <h1 style='text-align:center;'>☁️ WordScope</h1>
    <p style='text-align:center;color:gray;'>
    Explore trending topics using intelligent word clouds
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# ------------------ TABS ------------------
tab1, tab2, tab3 = st.tabs(
    ["🔥 Tech Trends", "🤖 AI & ML", "📊 Data Science"]
)


# ------------------ TAB TEMPLATE ------------------
def tab_ui(default_topic, key):
    col1, col2 = st.columns([1, 2])

    with col1:
        topic = st.text_input("Enter Topic", default_topic, key=key)
        generate = st.button("🚀 Generate Analysis", key=f"btn_{key}")

    with col2:
        if generate:
            with st.spinner("Fetching & analysing data..."):
                titles = fetch_reddit_data(topic)
                wc, table, msg = build_wordcloud(titles, word_limit)

            st.info(msg)

            if wc:
                st.image(wc.to_array(), use_container_width=True)

                if show_table:
                    st.subheader("📌 Top Keywords")
                    st.dataframe(table, use_container_width=True)


# ------------------ TAB CONTENT ------------------
with tab1:
    st.subheader("🔥 Technology Trends")
    tab_ui("technology innovation", "t1")

with tab2:
    st.subheader("🤖 Artificial Intelligence")
    tab_ui("artificial intelligence", "t2")

with tab3:
    st.subheader("📊 Data Science")
    tab_ui("data science", "t3")


# ------------------ FOOTER ------------------
st.divider()
st.markdown(
    "<p style='text-align:center;color:gray;'>Built with Streamlit • TF-IDF • Reddit RSS</p>",
    unsafe_allow_html=True
)
